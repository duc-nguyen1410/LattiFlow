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
#include "lattiflow/detail/cell/boundary.hpp"
#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/output/checkpoint.hpp"
#include "lattiflow/detail/cell/collision.hpp"
#include "lattiflow/detail/output/derivatives.hpp"
#include "lattiflow/detail/cell/equilibrium.hpp"
#include "lattiflow/detail/uniform/fields.hpp"
#include "lattiflow/detail/formula/force_formula.hpp"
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
#include "lattiflow/detail/cell/weno_scalar.hpp"
#include "lattiflow/lattiflow.hpp"

#include "lattiflow/detail/bodies/ibm.hpp"
#include "lattiflow/detail/bodies/spring.hpp"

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
  void set_uniform(double rho, double ux, double uy, double uz) override {
    if (phase_on_) throw std::logic_error("lattiflow::set_uniform: with a phase field use set_phase()");
    if (S::dim == 2) uz = 0.0;
    clear_ibm_field();
    mark_state();
    shear_known_ = false;
    fill_state([&](const auto& F) {
      fill_uniform<S, Exec>(f_, f_next_, flags_, table_, F, brinkman_skip(), viscosity(),
                            rho, ux, uy, uz);
    });
    refill_scalars();
    time_step_ = flow_step_ = 0;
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
    clear_ibm_field();
    mark_state();
    shear_known_ = false;
    fill_state([&](const auto& F) {
      fill_from_fields<S, Exec>(f_, f_next_, flags_, table_, F, brinkman_skip(),
                                viscosity(), d_rho, d_u);
    });
    refill_scalars();
    time_step_ = flow_step_ = 0;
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
    if (interpolated_.count(id)) require_at_rest(b);
    const bool profile = table_host_(id).profile;  // set_boundary_profile() stays
    table_host_(id) = make_bc_entry<Real>(b, S::dim);
    types_[id] = b.type;
    table_host_(id).profile = profile && b.type == BoundaryType::Velocity;
    Kokkos::deep_copy(table_, table_host_);
  }

  void set_boundary_profile(CellId id, const std::vector<double>& u) override {
    if (!is_boundary(id) || id >= next_id_)
      throw std::invalid_argument("lattiflow::set_boundary_profile: id " + std::to_string(int(id)) +
                                  " was not returned by add_boundary()");
    if (types_[id] != BoundaryType::Velocity)
      throw std::invalid_argument("lattiflow::set_boundary_profile: boundary " +
                                  std::to_string(int(id)) + " is not a velocity boundary");
    if (u.size() != std::size_t(cells_) * S::dim)
      throw std::invalid_argument("lattiflow::set_boundary_profile: got " +
                                  std::to_string(u.size()) + " values, expected dim*nx*ny*nz = " +
                                  std::to_string(std::size_t(cells_) * S::dim));
    if (ids_host_.empty())
      throw std::logic_error("lattiflow::set_boundary_profile: call set_geometry() first (the "
                             "profile is stored at the cells marked with the id)");
    if (bc_u_.data() == nullptr) bc_u_ = FView("lattiflow::bc_profile", cfg_.nx, cfg_.ny, cfg_.nz, 3);
    auto h = Kokkos::create_mirror_view(bc_u_);
    Kokkos::deep_copy(h, bc_u_);
    for (int x = 0; x < cfg_.nx; ++x)
      for (int y = 0; y < cfg_.ny; ++y)
        for (int z = 0; z < cfg_.nz; ++z) {
          const std::size_t c = (std::size_t(x) * cfg_.ny + y) * cfg_.nz + z;
          if (ids_host_[c] != id) continue;
          for (int a = 0; a < S::dim; ++a) h(x, y, z, a) = Real(u[std::size_t(a) * cells_ + c]);
        }
    Kokkos::deep_copy(bc_u_, h);
    table_host_(id).profile = true;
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
    if (pm_.has(id)) {  // a moving shape: its drag is not in the table of the kernels
      PorousMotionT::set_zone(pm_.body(id), make_porous_entry<double>(z));
      return;
    }
    table_host_(id) = make_porous_entry<Real>(z);
    Kokkos::deep_copy(table_, table_host_);
  }

  // Zone `id` becomes a body that moves (porous_motion.hpp): its cells are fluid cells again
  // and its entry in the table of the kernels has no drag.
  void move_porous(CellId id, const PorousCoverage& cover, const GeometryOptions& o) override {
    if (id < kFirstPorousId || id >= next_porous_ || pm_.has(id))
      throw std::invalid_argument("lattiflow::move_porous: id " + std::to_string(int(id)) +
                                  " is not a porous zone at rest");
    const BcEntry<Real> e = table_host_(id);
    BcEntry<double> zone;
    zone.porosity = e.porosity;
    zone.inv_k = e.inv_k;
    zone.fe = e.fe;
    pm_.add(id, zone, PorousCoverageGrid{cover.n, cover.spacing, cover.origin, cover.centre, cover.values}, o);
    table_host_(id) = BcEntry<Real>{};
    Kokkos::deep_copy(table_, table_host_);
    bool marked = false;
    for (CellId& c : ids_host_)
      if (c == id) c = kFluid, marked = true;
    if (marked) upload_ids();
    if (ib_field_[0].extent(0) == 0)
      for (auto& f : ib_field_) f = CView("lattiflow::ibm_field", cfg_.nx, cfg_.ny, cfg_.nz);
  }

  void mark_porous(CellId id, const std::vector<CellId>& inside) override {
    if (id < kFirstPorousId || id >= next_porous_)
      throw std::invalid_argument("lattiflow::mark_porous: id " + std::to_string(int(id)) +
                                  " was not returned by add_porous()");
    if (inside.size() != std::size_t(cells_))
      throw std::invalid_argument("lattiflow::mark_porous: got " + std::to_string(inside.size()) +
                                  " values, expected nx*ny*nz = " + std::to_string(cells_));
    if (ids_host_.empty()) ids_host_.assign(std::size_t(cells_), kFluid);
    for (std::size_t k = 0; k < inside.size(); ++k)
      if (inside[k] && !is_boundary(ids_host_[k])) ids_host_[k] = id;
    upload_ids();
    has_boundaries_ = true;  // a porous zone: the general kernel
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
    if (pm_.has(id)) {
      auto& p = pm_.body(id);
      PorousMotionT::set_motion(p, velocity, angular_velocity);
      if (p.spring)
        for (int a = 0; a < 3; ++a)
          if (p.dyn.free[a]) p.s.V[a] = p.dyn.v[a];
      return;
    }
    IbmBody& b = ibm_body(id, "set_body_motion");
    set_motion(b.s, velocity, angular_velocity);
    if (b.spring)  // the free axes keep their own velocity
      for (int a = 0; a < 3; ++a)
        if (b.dyn.free[a]) b.s.V[a] = b.dyn.v[a];
  }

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

  std::vector<BodyRecord> body_history(CellId id, bool clear) override {
    if (pm_.has(id)) {
      auto& p = pm_.body(id);
      if (!p.spring)
        throw std::invalid_argument("lattiflow::body_history: id " + std::to_string(int(id)) +
                                    " is not a spring-mounted body");
      std::vector<BodyRecord> h = p.history;
      if (clear) p.history.clear();
      return h;
    }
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
    if (pm_.has(id)) return pm_.force(id, centre);
    if (id >= kFirstPorousId && id < next_porous_) return porous_force(id, centre);
    if (!is_boundary(id) || id >= next_id_)
      throw std::invalid_argument("lattiflow::boundary_force: id " + std::to_string(int(id)) +
                                  " is not a registered boundary or porous zone");
    no_phase("boundary_force");
    if (shape_.num_links() > 0)
      throw std::logic_error("lattiflow::boundary_force: not available with the links of a shape "
                             "(set_shape_links)");
    using Fn = MomentumExchange<S, Real, FView, FlagView, TableView, LinkIdx, LinkQ>;
    Fn fn{6, f_, flags_, table_, link_row_, link_q_, id, cfg_.nx, cfg_.ny, cfg_.nz,
          {centre[0], centre[1], centre[2]}, bc_u_};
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
    pm_.clear();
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

  void set_body_force_field(const std::vector<double>& f) override {
    const std::size_t n = std::size_t(cells_);
    if (!f.empty() && f.size() != n * S::dim)
      throw std::invalid_argument("lattiflow::set_body_force_field: got " + std::to_string(f.size()) +
                                  " values, expected dim*nx*ny*nz = " + std::to_string(n * S::dim));
    bool any = false;
    for (double v : f) {
      if (!std::isfinite(v))
        throw std::invalid_argument("lattiflow::set_body_force_field: the force must be finite");
      any = any || v != 0.0;
    }
    // New views: state_forcing_ keeps the old ones until the next step.
    for (int k = 0; k < S::dim; ++k) {
      force_base_[k] = any ? to_cells(f.data() + k * n, "lattiflow::body_force_field") : CView();
      if (!has_force_formula()) force_field_[k] = force_base_[k];
    }
    Kokkos::fence();
  }

  void set_body_force_formula(const std::vector<Formula>& force) override {
    if (!force.empty() && int(force.size()) != S::dim)
      throw std::invalid_argument("lattiflow::set_body_force_formula: one formula per component is needed");
    for (const Formula& f : force) {
      check_formula(f, "set_body_force_formula", kReadsTime | kReadsVelocity);
      if (f.op.size() > std::size_t(kMaxFormulaOps))
        throw std::invalid_argument("lattiflow::set_body_force_formula: a component has " +
                                    std::to_string(f.op.size()) + " operations, at most " +
                                    std::to_string(kMaxFormulaOps) + " are possible");
      for (int s = 0; s < int(scalars_.size()); ++s)
        if (scalars_[s].fv && names(f, s)) no_fv_force("set_body_force_formula");
    }
    change_force([&] { force_formula_ = force; });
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

  // The finite-volume schemes: one value per cell (weno_scalar.hpp), advanced in
  // windows of flow steps by advance_fv().
  int add_scalar(double diffusivity, ScalarScheme scheme, double turbulent_prandtl) override {
    check_turbulent_prandtl(turbulent_prandtl, cfg_.smagorinsky);
    if (scheme == ScalarScheme::Lattice) {
      const int s = add_scalar(diffusivity);
      scalars_[s].prandtl = turbulent_prandtl;
      return s;
    }
    if (!(diffusivity > 0.0))
      throw std::invalid_argument("lattiflow::add_scalar: diffusivity must be > 0");
    fv_check_diffusivity(diffusivity, "add_scalar");
    if (int(scalars_.size()) >= kMaxScalars)
      throw std::runtime_error("lattiflow::add_scalar: at most " + std::to_string(kMaxScalars) +
                               " scalars are supported");
    const std::size_t need = fv_scalar_bytes() + (any_fv() ? 0 : fv_work_bytes());
    const std::size_t avail = free_device_bytes<Exec>();
    if (need > avail)
      throw std::runtime_error("lattiflow::add_scalar: needs " + std::to_string(need / 1073741824.0) +
                               " GiB but only " + std::to_string(avail / 1073741824.0) +
                               " GiB is free on " + Exec::name());
    ScalarField f;
    if (any_reaction())
      throw std::logic_error("lattiflow::add_scalar: a finite-volume scalar cannot be combined with a "
                             "reaction (set_reaction) yet");
    f.fv = true;
    f.scheme = scheme;
    f.h = FView("lattiflow::h_fv", cfg_.nx, cfg_.ny, cfg_.nz, 0);
    f.h_next = f.h;
    f.c = CView("lattiflow::c", cfg_.nx, cfg_.ny, cfg_.nz);
    f.c_mid = CView("lattiflow::c_mid", cfg_.nx, cfg_.ny, cfg_.nz);
    f.c_prev = CView("lattiflow::c_prev", cfg_.nx, cfg_.ny, cfg_.nz);
    f.diffusivity = diffusivity;
    f.prandtl = turbulent_prandtl;
    if (turbulent_prandtl > 0.0 && !fv_nut_.data())
      fv_nut_ = CView("lattiflow::fv_eddy_viscosity", cfg_.nx, cfg_.ny, cfg_.nz);
    if (!fv_c1_.data()) {  // work buffers shared by the finite-volume scalars
      fv_c1_ = CView("lattiflow::fv_c1", cfg_.nx, cfg_.ny, cfg_.nz);
      fv_c2_ = CView("lattiflow::fv_c2", cfg_.nx, cfg_.ny, cfg_.nz);
      fv_rho_ = DensityView("lattiflow::fv_rho", cfg_.nx, cfg_.ny, cfg_.nz);
      fv_rho1_ = DensityView("lattiflow::fv_rho1", cfg_.nx, cfg_.ny, cfg_.nz);
      fv_ex_ = CView("lattiflow::fv_exchange", cfg_.nx, cfg_.ny, cfg_.nz);
      fv_js_ = FView("lattiflow::fv_links", cfg_.nx, cfg_.ny, cfg_.nz, S::dim);
    }
    scalars_.push_back(f);
    return int(scalars_.size()) - 1;
  }

  void set_scalar_bounds(int s, double lower, double upper) override {
    ScalarField& sc = fv_field(s, "set_scalar_bounds");
    fv_check_bounds(lower, upper);
    if (fv_bounded(sc.scheme, lower, upper) && !fv_anti_.data()) {
      const std::size_t avail = free_device_bytes<Exec>();
      if (fv_anti_bytes() > avail)
        throw std::runtime_error("lattiflow::set_scalar_bounds: needs " +
                                 std::to_string(fv_anti_bytes() / 1073741824.0) + " GiB but only " +
                                 std::to_string(avail / 1073741824.0) + " GiB is free on " + Exec::name());
      fv_anti_ = FView("lattiflow::fv_anti", cfg_.nx, cfg_.ny, cfg_.nz, S::dim + 1);
    }
    sc.lo = lower;
    sc.hi = upper;
  }

  int num_scalars() const override { return int(scalars_.size()); }
  ScalarScheme scalar_scheme(int s) const override {
    return field(s, "scalar_scheme").scheme;
  }
  double scalar_diffusivity(int s) const override {
    return field(s, "scalar_diffusivity").diffusivity;
  }

  void set_scalar_uniform(double value, int s) override {
    ScalarField& sc = field(s, "set_scalar_uniform");
    if (sc.fv) {
      Kokkos::deep_copy(sc.c, Real(value));
      Kokkos::deep_copy(sc.c_mid, sc.c);
      sc.have_prev = false;
      Kokkos::fence();
      return;
    }
    with_reactions(s, [&] {
      with_output_forcing([&](const auto& F) {
        fill_scalar<S, SS, Exec>(sc.h, sc.h_next, sc.c, f_, flags_, table_, F,
                                 state_viscosity_, ScalarView(), value, sources(), s,
                                 adj_.state_alpha());
      });
    });
    Kokkos::fence();
  }

  void set_scalar(const std::vector<double>& values, int s) override {
    ScalarField& sc = field(s, "set_scalar");
    if (values.size() != std::size_t(cells_))
      throw std::invalid_argument("lattiflow::set_scalar: got " + std::to_string(values.size()) +
                                  " values, expected nx*ny*nz = " + std::to_string(cells_));
    HostScalar hv(const_cast<double*>(values.data()), cfg_.nx, cfg_.ny, cfg_.nz);
    auto dv = Kokkos::create_mirror_view_and_copy(Mem(), hv);
    if (sc.fv) {
      Kokkos::deep_copy(sc.c, cells_from<Real, CView, Exec>(dv, cfg_.nx, cfg_.ny, cfg_.nz,
                                                            "lattiflow::scalar_values"));
      Kokkos::deep_copy(sc.c_mid, sc.c);
      sc.have_prev = false;
      Kokkos::fence();
      return;
    }
    with_reactions(s, [&] {
      with_output_forcing([&](const auto& F) {
        fill_scalar<S, SS, Exec>(sc.h, sc.h_next, sc.c, f_, flags_, table_, F,
                                 state_viscosity_, dv, 0.0, sources(), s, adj_.state_alpha());
      });
    });
    Kokkos::fence();
  }

  std::vector<double> scalar(int s) const override {
    const ScalarField& sc = field(s, "scalar");
    std::vector<double> out(static_cast<std::size_t>(cells_));
    ScalarView d("lattiflow::scalar", cfg_.nx, cfg_.ny, cfg_.nz);
    compute_scalar<SS, Exec>(sc.h, flags_, table_, d, s, stored_value(s));
    Kokkos::deep_copy(HostScalar(out.data(), cfg_.nx, cfg_.ny, cfg_.nz), d);
    return out;
  }

  double total_scalar(int s) const override {
    const ScalarField& sc = field(s, "total_scalar");
    if (sc.fv) return fv_total(sc.c);
    if (source_on(s)) return sum_cells<Exec>(sc.c, flags_);  // sum_i h_i = C + Q/2 there
    return sum_populations<SS, Exec>(sc.h, flags_);
  }

  // ---- scalar source terms and sponge layers ----------------------------------
  void set_scalar_source(int s, const ScalarSource& src) override {
    ScalarField& sc = field(s, "set_scalar_source");
    if (!src.field.empty() && src.field.size() != std::size_t(cells_))
      throw std::invalid_argument("lattiflow::set_scalar_source: field has " +
                                  std::to_string(src.field.size()) +
                                  " values, expected nx*ny*nz = " + std::to_string(cells_));
    const ScalarSourcesT before = sources();
    if (!before.on[s]) refresh_value(s);
    sc.rate = src.rate;
    for (int k = 0; k < 3; ++k) sc.g[k] = k < S::dim ? src.velocity[k] : 0.0;
    const bool any = std::any_of(src.field.begin(), src.field.end(), [](double v) { return v != 0.0; });
    sc.q = any ? to_cells(src.field.data(), "lattiflow::scalar_source") : CView();
    sc.q_formula = Formula();
    shift_source(s, before, sources());
    Kokkos::fence();
  }

  void set_scalar_source_formula(int s, const Formula& source) override {
    ScalarField& sc = field(s, "set_scalar_source_formula");
    if (sc.fv)
      throw std::logic_error("lattiflow::set_scalar_source_formula: finite-volume scalars "
                             "(ScalarScheme::Weno5, Muscl, ...) do not support a source formula yet");
    check_formula(source, "set_scalar_source_formula", kReadsTime);
    for (std::size_t j = 0; j < source.op.size(); ++j)
      if (reads(source, j))
        throw std::invalid_argument("lattiflow::set_scalar_source_formula: a source that depends on a scalar "
                                    "is a reaction (set_reaction)");
    if (source.op.size() > std::size_t(kMaxFormulaOps))
      throw std::invalid_argument("lattiflow::set_scalar_source_formula: the formula has " +
                                  std::to_string(source.op.size()) + " operations, at most " +
                                  std::to_string(kMaxFormulaOps) + " are possible");
    const ScalarSourcesT before = sources();
    if (!before.on[s]) refresh_value(s);
    sc.q_formula = source;
    sc.q = source.op.empty() ? CView() : CView("lattiflow::scalar_source", cfg_.nx, cfg_.ny, cfg_.nz);
    fill_sources(double(time_step_));
    shift_source(s, before, sources());
    Kokkos::fence();
  }

  void set_reaction(int s, const Formula& reaction) override {
    ScalarField& sc = field(s, "set_reaction");
    if (any_fv())
      throw std::logic_error("lattiflow::set_reaction: finite-volume scalars (ScalarScheme::Weno5, Muscl, "
                             "...) do not support reactions yet, nor does a lattice scalar next to one");
    check_formula(reaction, "set_reaction", 0);
    std::size_t ops = reaction.op.size();
    for (const ScalarField& o : scalars_)
      if (&o != &sc) ops += o.reaction.op.size();
    if (ops > std::size_t(kMaxFormulaOps))
      throw std::invalid_argument("lattiflow::set_reaction: the reactions of all scalars have " +
                                  std::to_string(ops) + " operations, at most " +
                                  std::to_string(kMaxFormulaOps) + " are possible");
    for (int k = 0; k < int(scalars_.size()); ++k)  // the values that the formula reads
      if (!source_on(k)) refresh_value(k);
    with_reactions(kNoScalar, [&] { sc.reaction = reaction; });
    Kokkos::fence();
  }

  void set_viscosity(const Formula& nu, double lowest, double highest) override {
    if (nu.op.empty()) {
      viscosity_formula_ = Formula();
      nu_rate_ = nu_shear_ = CView();
      return;
    }
    check_formula(nu, "set_viscosity", kReadsShearRate);
    if (nu.op.size() > std::size_t(kMaxFormulaOps))
      throw std::invalid_argument("lattiflow::set_viscosity: the formula has " +
                                  std::to_string(nu.op.size()) + " operations, at most " +
                                  std::to_string(kMaxFormulaOps) + " are possible");
    if (!(lowest > 0.0 && highest >= lowest && std::isfinite(highest)))
      throw std::invalid_argument("lattiflow::set_viscosity: the limits must be 0 < lowest <= highest");
    check_viscosity_support("set_viscosity");
    for (int s = 0; s < int(scalars_.size()); ++s)  // the values that the formula reads
      if (!source_on(s)) refresh_value(s);
    viscosity_formula_ = nu;
    nu_lowest_ = lowest;
    nu_highest_ = highest;
    nu_fixed_ = std::all_of(nu.op.begin(), nu.op.end(), [](int o) {
      return o != Formula::Scalar && o != Formula::ShearRate && o < Formula::Decay;
    });
    if (!nu_rate_.data()) nu_rate_ = CView("lattiflow::viscosity_rate", cfg_.nx, cfg_.ny, cfg_.nz);
    if (std::find(nu.op.begin(), nu.op.end(), int(Formula::ShearRate)) == nu.op.end()) {
      nu_shear_ = CView();
    } else if (!nu_shear_.data()) {
      nu_shear_ = CView("lattiflow::shear_rate", cfg_.nx, cfg_.ny, cfg_.nz);
      shear_known_ = false;
    }
    update_viscosity();
    Kokkos::fence();
  }

  std::vector<double> viscosity_field() const override {
    std::vector<double> out(std::size_t(cells_), viscosity());
    if (!has_viscosity()) return out;
    if (!nu_fixed_) update_viscosity();
    const auto rate = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), nu_rate_);
    HostScalar h(out.data(), cfg_.nx, cfg_.ny, cfg_.nz);
    for (int x = 0; x < cfg_.nx; ++x)
      for (int y = 0; y < cfg_.ny; ++y)
        for (int z = 0; z < cfg_.nz; ++z) h(x, y, z) = (1.0 / double(rate(x, y, z)) - 0.5) / 3.0;
    return out;
  }

  long long viscosity_limited() const override {
    if (!has_viscosity()) return 0;
    long long n = 0;
    Kokkos::parallel_reduce("lattiflow::viscosity_limited",
                            Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, cells_),
                            viscosity_fill(), n);
    return n;
  }

  void set_sponge(const Sponge& sp) override {
    const std::size_t n = std::size_t(cells_);
    const int ns = int(scalars_.size());
    if (!sp.rate.empty() && sp.rate.size() != n)
      throw std::invalid_argument("lattiflow::set_sponge: rate has " + std::to_string(sp.rate.size()) +
                                  " values, expected nx*ny*nz = " + std::to_string(n));
    for (double w : sp.directions)
      if (!(w >= 0.0 && w <= 1.0))
        throw std::invalid_argument("lattiflow::set_sponge: directions are factors of the rate, "
                                    "each from 0 to 1 (got " + std::to_string(w) + ")");
    for (double w : sp.rotation)
      if (!(w >= -1.0 && w <= 1.0))
        throw std::invalid_argument("lattiflow::set_sponge: the rotation is a factor of the rate, "
                                    "each component from -1 to 1 (got " + std::to_string(w) + ")");
    bool any = false;
    for (double r : sp.rate) {
      if (!(r >= 0.0 && r < 2.0))
        throw std::invalid_argument(
            "lattiflow::set_sponge: the rate must be >= 0 and below 2 per time step (got " +
            std::to_string(r) + "). A difference to the target shrinks by (1 - rate/2) / (1 + "
            "rate/2) per step: at rate 2 it is gone in one step and the velocity of the cell "
            "can no longer be read from its populations. Use rates well below 1.");
      any = any || r > 0.0;
    }
    if (!sp.velocity_field.empty() && sp.velocity_field.size() != n * S::dim)
      throw std::invalid_argument("lattiflow::set_sponge: the target velocity field has " +
                                  std::to_string(sp.velocity_field.size()) +
                                  " values, expected dim*nx*ny*nz = " + std::to_string(n * S::dim));
    if (int(sp.scalars.size()) > ns || int(sp.scalar_fields.size()) > ns)
      throw std::invalid_argument("lattiflow::set_sponge: got scalar targets for " +
                                  std::to_string(std::max(sp.scalars.size(), sp.scalar_fields.size())) +
                                  " scalars, but the solver has " + std::to_string(ns) +
                                  " (call add_scalar() first)");
    for (std::size_t s = 0; s < sp.scalar_fields.size(); ++s)
      if (!sp.scalar_fields[s].empty() && sp.scalar_fields[s].size() != n)
        throw std::invalid_argument("lattiflow::set_sponge: the target field of scalar " +
                                    std::to_string(s) + " has " +
                                    std::to_string(sp.scalar_fields[s].size()) +
                                    " values, expected nx*ny*nz = " + std::to_string(n));
    if (any && rot_.data() != nullptr && !plain_sponge(sp.directions, sp.rotation))
      throw std::logic_error("lattiflow::set_sponge: with a rotation that differs from plane to "
                             "plane (set_rotation_profile) the sponge needs the same rate in "
                             "every direction and no rotation of its own");
    const ScalarSourcesT before = sources();
    for (int s = 0; s < ns; ++s)
      if (!before.on[s]) refresh_value(s);
    sponge_sig_ = any ? to_cells(sp.rate.data(), "lattiflow::sponge_rate") : CView();
    sponge_max_ = any ? *std::max_element(sp.rate.begin(), sp.rate.end()) : 0.0;
    const bool profile = any && !sp.velocity_field.empty();
    for (int k = 0; k < 3; ++k) {
      sponge_u_[k] = k < S::dim ? sp.velocity[k] : 0.0;
      sponge_w_[k] = k < S::dim ? sp.directions[k] : 1.0;
      sponge_w_[3 + k] = S::dim == 3 || k == 2 ? sp.rotation[k] : 0.0;  // 2D: about z
      sponge_uf_[k] = CView();
      if (profile)  // the third component of a 2D profile is zero
        sponge_uf_[k] = k < S::dim ? to_cells(sp.velocity_field.data() + k * n, "lattiflow::sponge_u")
                                   : CView("lattiflow::sponge_u", cfg_.nx, cfg_.ny, cfg_.nz);
    }
    for (int s = 0; s < ns; ++s) {
      ScalarField& sc = scalars_[s];
      const std::size_t k = std::size_t(s);
      sc.relax = false;
      sc.target = 0.0;
      sc.target_field = CView();
      if (!any) continue;
      if (k < sp.scalar_fields.size() && !sp.scalar_fields[k].empty()) {
        sc.relax = true;
        sc.target_field = to_cells(sp.scalar_fields[k].data(), "lattiflow::sponge_c");
      } else if (k < sp.scalars.size() && !std::isnan(sp.scalars[k])) {
        sc.relax = true;
        sc.target = sp.scalars[k];
      }
    }
    const ScalarSourcesT after = sources();
    for (int s = 0; s < ns; ++s) shift_source(s, before, after);
    update_rotation_target();
    Kokkos::fence();
  }

  void set_rotation_profile(const std::vector<double>& f) override {
    if (f.empty()) {
      rot_ = RotView();
      update_rotation_target();
      return;
    }
    if (S::dim != 3)
      throw std::invalid_argument("lattiflow::set_rotation_profile: a rotation that differs from "
                                  "plane to plane of the z axis needs a 3D solver");
    if (f.size() != std::size_t(3) * cfg_.nz)
      throw std::invalid_argument("lattiflow::set_rotation_profile: got " +
                                  std::to_string(f.size()) + " values, expected 3*nz = " +
                                  std::to_string(3 * cfg_.nz));
    for (double v : f)
      if (!(v > -2.0 && v < 2.0))
        throw std::invalid_argument(
            "lattiflow::set_rotation_profile: each component of the Coriolis parameter must be "
            "below 2 in size, per time step (got " + std::to_string(v) + ")");
    if (sponge_sig_.data() != nullptr &&
        !plain_sponge({sponge_w_[0], sponge_w_[1], sponge_w_[2]},
                      {sponge_w_[3], sponge_w_[4], sponge_w_[5]}))
      throw std::logic_error("lattiflow::set_rotation_profile: cannot be combined with a sponge "
                             "whose rate differs between the directions or that has a rotation "
                             "of its own (a drag, a uniform rotation)");
    // The rate of a plane is its largest component, as for the uniform rotation
    // of Sponge: the same numbers reach the kernel when all planes are equal.
    // A new view: state_forcing_ keeps the old one until the next step.
    Kokkos::View<Real* [4], DeviceT> dev("lattiflow::rotation_profile", cfg_.nz);
    auto host = Kokkos::create_mirror_view(dev);
    for (int z = 0; z < cfg_.nz; ++z) {
      const double* v = f.data() + 3 * z;
      const double rate = std::max({std::abs(v[0]), std::abs(v[1]), std::abs(v[2])});
      host(z, 0) = Real(rate);
      for (int k = 0; k < 3; ++k) host(z, 1 + k) = rate > 0.0 ? Real(v[k] / rate) : Real(0);
    }
    Kokkos::deep_copy(dev, host);
    rot_ = dev;
    update_rotation_target();
    Kokkos::fence();
  }

  // ---- buoyancy --------------------------------------------------------------
  void set_gravity(double gx, double gy, double gz) override {
    gravity_[0] = gx;
    gravity_[1] = gy;
    gravity_[2] = S::dim == 3 ? gz : 0.0;
    // The value per cell of a scalar is kept only while a force or source reads it.
    for (int s = 0; s < int(scalars_.size()); ++s)
      if (!source_on(s)) refresh_value(s);
    Kokkos::fence();
  }

  void set_buoyancy(int s, double expansion, double reference) override {
    ScalarField& sc = field(s, "set_buoyancy");
    sc.expansion = expansion;
    sc.reference = reference;
    // The stored per-cell value is only kept up to date for buoyant scalars
    // and scalars with a source term: refresh it from the populations.
    if (!source_on(s)) refresh_value(s);
    Kokkos::fence();
  }

  void set_buoyancy_field(int s, const std::vector<double>& b, double reference) override {
    ScalarField& sc = field(s, "set_buoyancy_field");
    const std::size_t n = std::size_t(cells_);
    if (!b.empty() && b.size() != n * S::dim)
      throw std::invalid_argument("lattiflow::set_buoyancy_field: got " + std::to_string(b.size()) +
                                  " values, expected dim*nx*ny*nz = " + std::to_string(n * S::dim));
    if (!std::all_of(b.begin(), b.end(), [](double v) { return std::isfinite(v); }))
      throw std::invalid_argument("lattiflow::set_buoyancy_field: the buoyancy must be finite in every cell");
    if (sc.fv && !b.empty()) no_fv_force("set_buoyancy_field");
    change_force([&] {
      for (int k = 0; k < S::dim; ++k)
        sc.buoyancy[k] = b.empty() ? CView() : to_cells(b.data() + k * n, "lattiflow::buoyancy_field");
      sc.buoyancy_reference = reference;
    });
  }

  // ---- time stepping -----------------------------------------------------
  void run(int steps) override {
    if (steps < 0) throw std::invalid_argument("lattiflow::run: steps must be >= 0");
    Kokkos::fence();
    const FlushDenormals flush;
    const SteadyTimer timer;
    advance_sampled(steps);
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
      with_output_forcing([&](const auto& F) {
        compute_moments<S, Exec>(f_, flags_, table_, F, d_rho, VectorView(), state_viscosity_);
      });
    Kokkos::deep_copy(HostScalar(out.data(), cfg_.nx, cfg_.ny, cfg_.nz), d_rho);
    return out;
  }

  std::vector<double> velocity() const override {
    std::vector<double> out(static_cast<std::size_t>(cells_) * S::dim);
    VectorView d_u("lattiflow::u", S::dim, cfg_.nx, cfg_.ny, cfg_.nz);
    if (phase_on_)
      phase_outputs(ScalarView(), ScalarView(), ScalarView(), d_u);
    else
      with_output_forcing([&](const auto& F) {
        compute_moments<S, Exec>(f_, flags_, table_, F, ScalarView(), d_u, state_viscosity_,
                                  bc_u_);
      });
    adj_.fix_velocity(d_u, flags_, cfg_);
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
    if (which >= 0) no_populations(which, "populations");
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
    if (which >= 0) no_populations(which, "set_populations");
    if (which >= 0 && any_reaction())
      throw std::logic_error("lattiflow::set_populations: not for a scalar while a reaction is set "
                             "(set_reaction)");
    FView dst = which < 0 ? f_ : field(which, "set_populations").h;
    const int q = int(dst.extent(3));
    if (values.size() != std::size_t(cells_) * q)
      throw std::invalid_argument("lattiflow::set_populations: got " +
                                  std::to_string(values.size()) + " values, expected nx*ny*nz*" +
                                  std::to_string(q));
    HostPops h(const_cast<double*>(values.data()), cfg_.nx, cfg_.ny, cfg_.nz, q);
    auto d = Kokkos::create_mirror_view_and_copy(Mem(), h);
    copy_populations<Exec>(dst, d);
    if (which < 0) mark_state(), shear_known_ = force_prev_known_ = false;  // the outputs read f* with the force set now
    if (which >= 0 && source_on(which)) {  // sum_i h_i = C + Q/2
      with_output_forcing([&](const auto& F) {
        scalar_from_populations<S, SS, Exec>(dst, scalars_[which].c, f_, flags_, table_,
                                             F, state_viscosity_, sources(), which);
      });
    } else if (which >= 0) {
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

  // The state of a finite-volume scalar (lattiflow.hpp): c, then c_prev.
  std::vector<double> fv_state(int s) const override {
    const ScalarField& sc = fv_field(s, "fv_state");
    std::vector<double> out(2 * std::size_t(cells_));
    ScalarView d("lattiflow::fv_state", cfg_.nx, cfg_.ny, cfg_.nz);
    for (int k = 0; k < 2; ++k) {
      compute_scalar<SS, Exec>(sc.h, flags_, table_, d, s, k == 1 && sc.have_prev ? sc.c_prev : sc.c);
      Kokkos::deep_copy(HostScalar(out.data() + k * std::size_t(cells_), cfg_.nx, cfg_.ny, cfg_.nz),
                        d);
    }
    return out;
  }

  void set_fv_state(const std::vector<double>& values, int s) override {
    ScalarField& sc = fv_field(s, "set_fv_state");
    if (values.size() != 2 * std::size_t(cells_))
      throw std::invalid_argument("lattiflow::set_fv_state: got " + std::to_string(values.size()) +
                                  " values, expected 2*nx*ny*nz = " + std::to_string(2 * cells_));
    Kokkos::deep_copy(sc.c, to_cells(values.data(), "lattiflow::fv_state"));
    Kokkos::deep_copy(sc.c_prev, to_cells(values.data() + cells_, "lattiflow::fv_state"));
    Kokkos::deep_copy(sc.c_mid, sc.c);  // the buoyancy that the outputs see, as set_scalar
    sc.have_prev = true;
    Kokkos::fence();
  }

  int fv_last_window() const override { return fv_m_prev_; }
  void set_fv_last_window(int steps) override {
    if (steps < 1)
      throw std::invalid_argument("lattiflow::set_fv_last_window: steps must be >= 1 (got " +
                                  std::to_string(steps) + ")");
    fv_m_prev_ = steps;
  }

  void set_fv_window(int steps) override {
    if (steps < 0)
      throw std::invalid_argument("lattiflow::set_fv_window: steps must be >= 0, 0 for a window "
                                  "chosen from the flow (got " + std::to_string(steps) + ")");
    fv_fixed_ = steps;
  }
  int fv_window() const override { return fv_fixed_; }
  int fv_last_parts() const override { return fv_parts_; }
  int fv_adaptive_window(bool margin) override {
    if (!any_fv())
      throw std::logic_error("lattiflow::fv_adaptive_window: the solver has no finite-volume "
                             "scalar (add_scalar with ScalarScheme::Weno5, Muscl, ...)");
    return fv_start(false, margin);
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
    if (sc.fv) fv_check_diffusivity(diffusivity, "set_scalar_diffusivity");
    sc.diffusivity = diffusivity;
    sc.omega = Real(1.0 / (diffusivity / SS::cs2 + 0.5));
    sadj_.clear_field(s);
  }

  // ---- checkpoint and restart (checkpoint.hpp, docs/algorithms/checkpoint.md) --
  // Everything that changes in time; the setup (boundaries, geometry, bodies,
  // forces) is not in the file.
  void check_checkpoint() const override {
    no_fv_scalars("save_checkpoint", "checkpoints");
    if (pm_.active())
      throw std::logic_error("lattiflow::save_checkpoint: a checkpoint does not hold the position of "
                             "a moving porous shape yet; save populations() and body_position() instead");
  }

  void save_checkpoint(const std::string& path) const override {
    check_checkpoint();
    Kokkos::fence();
    CheckpointWriter w(path);
    const std::vector<index_t> bc = boundary_cells();
    checkpoint_header(w, "regular", lattice_name(S::dim, S::Q), cfg_.nx, cfg_.ny, cfg_.nz,
                      precision_name(sizeof(Real)), 1);
    w.header("scalars", static_cast<long long>(scalars_.size()));
    w.header("phase field", phase_on_ ? "on" : "off");
    if (has_viscosity()) w.header("viscosity", "formula");
    if (has_force_formula()) w.header("body force", "formula");
    w.header("boundary cells", static_cast<long long>(bc.size()));
    w.header("immersed bodies", static_cast<long long>(ibm_.size()));
    w.header("IBM markers", static_cast<long long>(ib_pos_.extent(0)));
    w.value(std::int64_t(time_step_));
    save_buffers(w, f_, f_next_, bc);
    w.array(state_forcing_.f, 3);  // the force of the last step (output_forcing())
    w.value(state_forcing_.n);
    w.array(&state_forcing_.b[0][0], std::size_t(kMaxScalars) * 3);
    for (const ScalarField& sc : scalars_) {
      save_buffers(w, sc.h, sc.h_next, bc);
      write_view(w, sc.c);
    }
    if (has_viscosity()) write_view(w, nu_shear_);
    if (has_force_formula())
      for (int k = 0; k < S::dim; ++k) write_view(w, force_field_[k]), write_view(w, force_prev_[k]);
    if (phase_on_) {
      save_buffers(w, ph_h_, ph_h_next_, bc);
      write_view(w, ph_phi_);
      write_view(w, ph_p_);
      for (const CView& u : ph_u_) write_view(w, u);
    }
    for (const IbmBody& b : ibm_) {
      w.value(b.s);
      w.array(b.v_last, 3);
      w.array(b.inertia, 3);
      w.array(b.dyn.x, 3);
      w.array(b.dyn.v, 3);
      w.array(b.dyn.a, 3);
      w.value(std::uint64_t(b.history.size()));
      w.array(b.history.data(), b.history.size());
    }
    if (!ibm_.empty()) {
      write_view(w, ib_pos_);
      write_view(w, ib_pos_used_);
      write_view(w, ib_force_);
      for (const CView& f : ib_field_) write_view(w, f);
    }
    const bool averages = avg_.sum1.data() != nullptr;
    w.value(int(averages));
    if (averages) {
      w.value(std::uint64_t(avg_.fields.size()));
      for (const std::string& f : avg_.fields) w.text(f);
      w.value(avg_.every);
      w.value(int(avg_.products));
      w.value(int(avg_.on));
      w.value(avg_.phase);
      w.value(std::int64_t(avg_.samples));
      write_view(w, avg_.shift);
      write_view(w, avg_.sum1);
      write_view(w, avg_.sum2);
    }
    checkpoint_viscosity(w, viscosity());
    w.close();
  }

  void load_checkpoint(const std::string& path) override {
    no_fv_scalars("load_checkpoint", "checkpoints");
    CheckpointReader r(path);
    const std::vector<index_t> bc = boundary_cells();
    check_header(r, "regular", lattice_name(S::dim, S::Q), cfg_.nx, cfg_.ny, cfg_.nz,
                 precision_name(sizeof(Real)), 1);
    r.expect("scalars", static_cast<long long>(scalars_.size()));
    r.expect("phase field", phase_on_ ? "on" : "off");
    if (has_viscosity()) r.expect("viscosity", "formula");
    if (has_force_formula()) r.expect("body force", "formula");
    r.expect("boundary cells", static_cast<long long>(bc.size()));
    r.expect("immersed bodies", static_cast<long long>(ibm_.size()));
    r.expect("IBM markers", static_cast<long long>(ib_pos_.extent(0)));
    time_step_ = flow_step_ = r.value<std::int64_t>();
    load_buffers(r, f_, f_next_, bc, "flow populations");
    mark_state();
    r.array(state_forcing_.f, 3, "force of the last step");
    state_forcing_.n = r.value<int>();
    r.array(&state_forcing_.b[0][0], std::size_t(kMaxScalars) * 3, "buoyancy of the last step");
    for (ScalarField& sc : scalars_) {
      load_buffers(r, sc.h, sc.h_next, bc, "scalar populations");
      read_view(r, sc.c, "scalar values");
    }
    if (has_viscosity()) read_view(r, nu_shear_, "shear rate");
    if (has_force_formula())
      for (int k = 0; k < S::dim; ++k)
        read_view(r, force_field_[k], "body force"), read_view(r, force_prev_[k], "body force");
    shear_known_ = force_prev_known_ = true;
    fill_sources(double(time_step_));
    if (phase_on_) {
      load_buffers(r, ph_h_, ph_h_next_, bc, "phase-field populations");
      read_view(r, ph_phi_, "phase field");
      read_view(r, ph_p_, "pressure");
      for (const CView& u : ph_u_) read_view(r, u, "velocity");
    }
    for (std::size_t k = 0; k < ibm_.size(); ++k) {
      IbmBody& b = ibm_[k];
      b.s = r.value<BodyState>();
      r.array(b.v_last, 3, "body velocity");
      r.array(b.inertia, 3, "body inertia");
      r.array(b.dyn.x, 3, "spring displacement");
      r.array(b.dyn.v, 3, "spring velocity");
      r.array(b.dyn.a, 3, "spring acceleration");
      b.history.resize(std::size_t(r.value<std::uint64_t>()));
      r.array(b.history.data(), b.history.size(), "body history");
      ib_state_host_(k) = b.s;
    }
    if (!ibm_.empty()) {
      Kokkos::deep_copy(ib_state_, ib_state_host_);
      read_view(r, ib_pos_, "IBM marker positions");
      read_view(r, ib_pos_used_, "IBM marker positions");
      read_view(r, ib_force_, "IBM marker forces");
      for (const CView& f : ib_field_) read_view(r, f, "IBM force field");
    }
    if (r.value<int>() != 0) {  // running averages: as in the run that wrote the file
      std::vector<std::string> fields(std::size_t(r.value<std::uint64_t>()));
      for (std::string& f : fields) f = r.text();
      const int every = r.value<int>();
      const bool products = r.value<int>() != 0;
      start_averaging(fields, every, products);
      avg_.on = r.value<int>() != 0;
      avg_.phase = r.value<int>();
      avg_.samples = r.value<std::int64_t>();
      read_view(r, avg_.shift, "averages (first sample)");
      read_view(r, avg_.sum1, "averages (sums)");
      read_view(r, avg_.sum2, "averages (sums of products)");
    } else {
      reset_averaging();  // the samples taken so far are of another history (as RefinedSolver)
    }
    Kokkos::fence();
  }

  // ---- zero-copy views ---------------------------------------------------------
  DeviceArray device_populations(int which) override {
    if (which >= 0) no_populations(which, "device_populations");
    const FView& src = which < 0 ? f_ : field(which, "device_populations").h;
    return view_of(src, int(sizeof(Real) * 8));
  }

  DeviceArray device_density() override {
    if (!out_rho_.data()) out_rho_ = ScalarView("lattiflow::rho_out", cfg_.nx, cfg_.ny, cfg_.nz);
    if (phase_on_)
      phase_outputs(ScalarView(), out_rho_, ScalarView(), VectorView());
    else
      with_output_forcing([&](const auto& F) {
        compute_moments<S, Exec>(f_, flags_, table_, F, out_rho_, VectorView(), state_viscosity_);
      });
    Kokkos::fence();
    return view_of(out_rho_, 64);
  }

  DeviceArray device_velocity() override {
    if (!out_u_.data()) out_u_ = VectorView("lattiflow::u_out", S::dim, cfg_.nx, cfg_.ny, cfg_.nz);
    if (phase_on_)
      phase_outputs(ScalarView(), ScalarView(), ScalarView(), out_u_);
    else
      with_output_forcing([&](const auto& F) {
        compute_moments<S, Exec>(f_, flags_, table_, F, ScalarView(), out_u_, state_viscosity_,
                                  bc_u_);
      });
    adj_.fix_velocity(out_u_, flags_, cfg_);
    Kokkos::fence();
    return view_of(out_u_, 64);
  }

  DeviceArray device_scalar(int s) override {
    const ScalarField& sc = field(s, "device_scalar");
    ScalarView& out = out_c_[s];
    if (!out.data()) out = ScalarView("lattiflow::scalar_out", cfg_.nx, cfg_.ny, cfg_.nz);
    compute_scalar<SS, Exec>(sc.h, flags_, table_, out, s, stored_value(s));
    Kokkos::fence();
    return view_of(out, 64);
  }

  // ---- point probes ------------------------------------------------------------
  std::vector<double> probe(const std::vector<std::array<int, 3>>& cells) const override {
    if (phase_on_) throw std::logic_error("lattiflow::probe: not available with a phase field");
    const CellsView d = cells_on_device(cells, "probe");
    ProbeView out("lattiflow::probes", 1, d.extent(0), probe_values());
    record_probes(d, out, 0);
    return brinkman_probes(cells, to_host(out));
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
    const SteadyTimer timer;
    for (int k = 0; k < samples; ++k) {
      advance_sampled(every);
      record_probes(d, out, k);
    }
    advance_sampled(steps - samples * every);
    Kokkos::fence();
    finish_run(steps, timer.seconds());
    return brinkman_probes(cells, to_host(out));
  }

  // ---- two-phase flow (phase_field.hpp, phase_step.hpp) ------------------------
  void add_phase_field(const PhaseField& p) override {
    if (kCorrectedEquilibrium<S>)
      throw std::invalid_argument("lattiflow::add_phase_field: two-phase flow does not support the "
                                  "corrected equilibrium (Config::equilibrium); use the standard one");
    if (first_order())
      throw std::invalid_argument("lattiflow::add_phase_field: two-phase flow does not support the "
                                  "first-order force term (Config::forcing); use the force term guo");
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
    time_step_ = flow_step_ = 0;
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

  // ---- post-processing (derivatives.hpp, reductions.hpp) ---------------------
  FieldData derived(const std::string& quantity, const FieldRef& fr,
                    const PostOptions& options) const override {
    const Post p = derived_post(quantity, fr, options);
    FieldData out;
    out.values.resize(p.v.size());
    Kokkos::deep_copy(Kokkos::View<double****, Kokkos::LayoutRight, Kokkos::HostSpace,
                                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                          out.values.data(), p.v.extent(0), cfg_.nx, cfg_.ny, cfg_.nz),
                      p.v);
    out.shape = full_shape(p);
    return out;
  }

  DeviceArray device_derived(const std::string& quantity, const FieldRef& fr,
                             const PostOptions& options) override {
    const Post p = derived_post(quantity, fr, options);
    RealPost& out = post_out_[quantity];
    if (!out.data() || out.extent(0) != p.v.extent(0))
      out = RealPost(Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::post_out"),
                     p.v.extent(0), cfg_.nx, cfg_.ny, cfg_.nz);
    const PostView v = p.v;
    const RealPost o = out;
    Kokkos::parallel_for(
        "lattiflow::post_cast", Kokkos::RangePolicy<Exec>(0, std::int64_t(v.size())),
        KOKKOS_LAMBDA(const std::int64_t k) { o.data()[k] = Real(v.data()[k]); });
    Kokkos::fence();
    DeviceArray a = view_of(out, int(sizeof(Real) * 8));
    a.shape = full_shape(p);
    a.strides.assign(a.shape.size(), 1);
    for (int k = int(a.shape.size()) - 2; k >= 0; --k) a.strides[k] = a.strides[k + 1] * a.shape[k + 1];
    return a;
  }

  std::vector<double> reduce(const std::string& op, const FieldRef& fr,
                             const ReduceOptions& opt) const override {
    const Post p = resolve(fr, opt.dx, "input");
    const PostView v = p.v;
    const int nc = int(v.extent(0));
    const int n[3] = {cfg_.nx, cfg_.ny, cfg_.nz};
    const int axis = opt.axis < 0 ? S::dim - 1 : opt.axis;
    if (axis >= S::dim) throw std::invalid_argument("lattiflow::reduce: axis out of range");
    Region<FlagView, PostView> reg;
    reg.flags = flags_;
    if (!opt.mask.empty()) reg.mask = resolve(opt.mask, opt.dx, "mask").v;
    for (int k = 0; k < 3; ++k) {
      reg.lo[k] = std::max(opt.lo[k], 0);
      reg.hi[k] = opt.hi[k] < 0 ? n[k] : std::min(opt.hi[k], n[k]);
    }
    const double dv = std::pow(opt.dx, S::dim);
    const auto sum = [&](int c, Accum kind) { return region_sum<Exec>(v, c, reg, kind); };
    std::vector<double> out;
    if (op == "integrate" || op == "mean") {
      const double count = op == "mean" ? sum(0, Accum::Count) : 0.0;
      for (int c = 0; c < nc; ++c)
        out.push_back(op == "mean" ? sum(c, Accum::Sum) / count : sum(c, Accum::Sum) * dv);
    } else if (op == "volume") {
      out.push_back(sum(0, Accum::Count) * dv);
    } else if (op == "norm1") {
      out.push_back(sum(-1, Accum::SumAbs) * dv);
    } else if (op == "norm2") {
      out.push_back(std::sqrt(sum(-1, Accum::SumSq) * dv));
    } else if (op == "rms") {
      out.push_back(std::sqrt(sum(-1, Accum::SumSq) / sum(0, Accum::Count)));
    } else if (op == "norm_inf" || op == "max" || op == "min") {
      double val;
      long long at;
      region_extremum<Exec>(v, (nc == 1 && op != "norm_inf") ? 0 : -1, reg, op == "min" ? -1 : 1,
                            val, at);
      out.push_back(val);
      if (op != "norm_inf") {
        const long long nyz = 1LL * cfg_.ny * cfg_.nz;
        out.push_back(at < 0 ? -1.0 : double(at / nyz));
        out.push_back(at < 0 ? -1.0 : double((at / cfg_.nz) % cfg_.ny));
        out.push_back(at < 0 ? -1.0 : double(at % cfg_.nz));
      }
    } else if (op == "plane_average") {
      PostView sums("lattiflow::plane_sums", nc, n[axis], 1, 1);
      Kokkos::View<double*, DeviceT> counts("lattiflow::plane_counts", n[axis]);
      plane_sums<Exec>(v, reg, axis, Kokkos::subview(sums, Kokkos::ALL, Kokkos::ALL, 0, 0), counts);
      auto hs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), sums);
      auto hc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), counts);
      for (int c = 0; c < nc; ++c)
        for (int q = 0; q < n[axis]; ++q)
          out.push_back(hc(q) > 0 ? hs(c, q, 0, 0) / hc(q) : std::nan(""));
    } else if (op == "surface_integral") {
      if (opt.index < 0 || opt.index >= n[axis])
        throw std::out_of_range("lattiflow::reduce: surface_integral index outside the grid");
      reg.lo[axis] = std::max(reg.lo[axis], opt.index);
      reg.hi[axis] = std::min(reg.hi[axis], opt.index + 1);
      for (int c = 0; c < nc; ++c) out.push_back(sum(c, Accum::Sum) * dv / opt.dx);
    } else {
      throw std::invalid_argument("lattiflow::reduce: unknown operation '" + op +
                                  "' (integrate, mean, volume, norm1, norm2, norm_inf, rms, "
                                  "max, min, plane_average, surface_integral)");
    }
    return out;
  }

  Nusselt nusselt(int s, int axis, double delta, double height) const override {
    const ScalarField& sc = field(s, "nusselt");
    no_phase("nusselt");
    no_diffusivity_field(s, "nusselt");
    check_nusselt(sc.prandtl);
    if (axis < 0) axis = S::dim - 1;
    if (axis >= S::dim) throw std::invalid_argument("lattiflow::nusselt: axis out of range");
    const int n[3] = {cfg_.nx, cfg_.ny, cfg_.nz};
    const PostView T = resolve(FieldRef("scalar:" + std::to_string(s)), 1.0, "input").v;
    // fluid planes lo .. hi along the axis, walls in the planes next to them
    Kokkos::View<double*, DeviceT> counts("lattiflow::nu_counts", n[axis]);
    PostView sums("lattiflow::nu_sums", 1, n[axis], 1, 1);
    Region<FlagView, PostView> all;
    all.flags = flags_;
    for (int k = 0; k < 3; ++k) all.hi[k] = n[k];
    plane_sums<Exec>(T, all, axis, Kokkos::subview(sums, Kokkos::ALL, Kokkos::ALL, 0, 0), counts);
    auto hc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), counts);
    int lo = -1, hi = -1;
    for (int q = 0; q < n[axis]; ++q)
      if (hc(q) > 0) {
        if (lo < 0) lo = q;
        hi = q;
      }
    if (lo < 0) throw std::runtime_error("lattiflow::nusselt: no fluid cells");
    std::vector<char> value_wall;
    for (int id = 0; id < kMaxBoundaryIds; ++id)
      value_wall.push_back(table_host_(id).scalar_type[s] == kScValue);
    require_value_walls(ids_host_, n, axis, lo, hi, value_wall);
    // wall value and one-sided wall gradient (quadratic through the wall
    // value at -1/2 and the fluid cells at 1/2, 3/2): dT/dn = (-8 Tw + 9 T0 - T1) / 3
    const auto wall = [&](int plane, int dir, double& tw, double& grad) {
      const FlagView flags = flags_;
      const int nn[3] = {n[0], n[1], n[2]};
      const int a = axis;
      double st = 0, sg = 0, cnt = 0;
      Kokkos::parallel_reduce(
          "lattiflow::nusselt_wall",
          Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {n[0], n[1], n[2]}),
          KOKKOS_LAMBDA(int x, int y, int z, double& t_acc, double& g_acc, double& c_acc) {
            const int p[3] = {x, y, z};
            if (p[a] != plane || is_boundary(flags(x, y, z))) return;
            int w[3] = {x, y, z}, f1[3] = {x, y, z};
            w[a] = wrap_n(p[a] - dir, nn[a]);
            f1[a] = wrap_n(p[a] + dir, nn[a]);
            if (!is_boundary(flags(w[0], w[1], w[2]))) return;
            const double Tw = T(0, w[0], w[1], w[2]), T0 = T(0, x, y, z);
            const double g = is_boundary(flags(f1[0], f1[1], f1[2]))
                                 ? 2.0 * (T0 - Tw)
                                 : (-8.0 * Tw + 9.0 * T0 - T(0, f1[0], f1[1], f1[2])) / 3.0;
            t_acc += Tw;
            g_acc += dir * g;  // d/dx_axis
            c_acc += 1.0;
          },
          st, sg, cnt);
      tw = cnt > 0 ? st / cnt : std::nan("");
      grad = cnt > 0 ? sg / cnt : std::nan("");
    };
    double tlo, glo, thi, ghi;
    wall(lo, +1, tlo, glo);
    wall(hi, -1, thi, ghi);
    Nusselt r;
    r.height = height > 0 ? height : double(hi - lo + 1);
    r.delta = delta > 0 ? delta : tlo - thi;
    const double H = r.height, dT = r.delta, kappa = sc.diffusivity, nu = viscosity();
    r.wall_low = -glo * H / dT;
    r.wall_high = -ghi * H / dT;
    r.wall = 0.5 * (r.wall_low + r.wall_high);
    // volume form: 1 + (<u_a T> - <u_a><T>) H / (kappa delta)
    const PostView u = resolve(FieldRef("velocity"), 1.0, "input").v;
    const PostView uT = buffer("q:nusselt_uT", 2);
    Kokkos::parallel_for(
        "lattiflow::nusselt_uT",
        Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {n[0], n[1], n[2]}),
        KOKKOS_LAMBDA(int x, int y, int z) {
          uT(0, x, y, z) = u(axis, x, y, z) * T(0, x, y, z);
          uT(1, x, y, z) = u(axis, x, y, z);
        });
    const double cnt = region_sum<Exec>(uT, 0, all, Accum::Count);
    const double m_uT = region_sum<Exec>(uT, 0, all, Accum::Sum) / cnt;
    const double m_u = region_sum<Exec>(uT, 1, all, Accum::Sum) / cnt;
    const double m_T = region_sum<Exec>(T, 0, all, Accum::Sum) / cnt;
    r.volume = 1.0 + (m_uT - m_u * m_T) * H / (kappa * dT);
    // dissipation forms
    const GridExt g = grid_ext(1.0);
    const PostView g2 = buffer("q:nusselt_g2", 1);
    gradient_quantity<Exec>(GradQuantity::GradSquared, u, flags_, g, nu, g2);
    const double eps_u = nu * region_sum<Exec>(g2, 0, all, Accum::Sum) / cnt;
    detail::gradient<Exec>(T, flags_, g, buffer("q:nusselt_gradT", S::dim));
    const PostView gT = buffer("q:nusselt_gradT", S::dim);
    const double eps_t = kappa * region_sum<Exec>(gT, -1, all, Accum::SumSq) / cnt;
    r.dissipation_t = eps_t * H * H / (kappa * dT * dT);
    const double gb = -gravity_[axis] * sc.expansion;
    r.prandtl = nu / kappa;
    r.rayleigh = gb * dT * H * H * H / (nu * kappa);
    r.dissipation_u = gb != 0.0 && !has_viscosity() ? 1.0 + eps_u * std::pow(H, 4) * r.prandtl * r.prandtl /
                                            (nu * nu * nu * r.rayleigh)
                                : std::nan("");
    return r;
  }

  std::array<double, 3> gravity() const override { return {gravity_[0], gravity_[1], gravity_[2]}; }
  std::array<double, 2> buoyancy(int s) const override {
    const ScalarField& sc = field(s, "buoyancy");
    return {sc.expansion, sc.reference};
  }

  // ---- time averages -----------------------------------------------------------
  void start_averaging(const std::vector<std::string>& fields, int every, bool products) override {
    if (fields.empty()) throw std::invalid_argument("lattiflow::start_averaging: no fields");
    if (every < 1) throw std::invalid_argument("lattiflow::start_averaging: every must be >= 1");
    for (const auto& f : fields)
      if (f.rfind("avg:", 0) == 0 || f.rfind("rms:", 0) == 0)
        throw std::invalid_argument("lattiflow::start_averaging: cannot average '" + f + "'");
    const bool same = avg_.sum1.data() && fields == avg_.fields && every == avg_.every &&
                      products == avg_.products;
    if (!same) {
      Averaging a;
      a.fields = fields;
      a.every = every;
      a.products = products;
      for (const auto& f : fields) {
        const Post p = resolve(FieldRef(f), 1.0, "input");
        a.offset.push_back(a.nk);
        a.comps.push_back(p.comp);
        a.nk += int(p.v.extent(0));
      }
      a.work = PostView("lattiflow::avg_work", a.nk, cfg_.nx, cfg_.ny, cfg_.nz);
      a.shift = PostView("lattiflow::avg_shift", a.nk, cfg_.nx, cfg_.ny, cfg_.nz);
      a.sum1 = PostView("lattiflow::avg_sum1", a.nk, cfg_.nx, cfg_.ny, cfg_.nz);
      a.sum2 = PostView("lattiflow::avg_sum2", products ? a.nk * (a.nk + 1) / 2 : 0, cfg_.nx,
                        cfg_.ny, cfg_.nz);
      avg_ = std::move(a);
    }
    avg_.on = true;
  }

  void stop_averaging() override { avg_.on = false; }

  void reset_averaging() override {
    if (avg_.sum1.data()) {
      Kokkos::deep_copy(avg_.sum1, 0.0);
      Kokkos::deep_copy(avg_.sum2, 0.0);
    }
    avg_.samples = 0;
    avg_.phase = 0;
  }

  long long averaging_samples() const override { return avg_.samples; }

  FieldData time_covariance(const std::string& a, const std::string& b) const override {
    const Post p = covariance(a, b);
    FieldData out;
    out.values.resize(p.v.size());
    Kokkos::deep_copy(Kokkos::View<double****, Kokkos::LayoutRight, Kokkos::HostSpace,
                                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                          out.values.data(), p.v.extent(0), cfg_.nx, cfg_.ny, cfg_.nz),
                      p.v);
    out.shape = full_shape(p);
    return out;
  }

  // ---- performance -------------------------------------------------------
  double last_run_seconds() const override { return last_seconds_; }
  double last_mlups() const override { return last_mlups_; }

  // Post-processing helpers: public because CUDA lambdas need a public enclosing function.
  // ---- post-processing (derivatives.hpp, reductions.hpp) ---------------------
  // Fields (c, x, y, z) in double, C order; comp: the component shape
  // ({} scalar, {dim} vector, {dim, dim} tensor, ...).
  using PostView = Kokkos::View<double****, Kokkos::LayoutRight, DeviceT>;
  using RealPost = Kokkos::View<Real****, Kokkos::LayoutRight, DeviceT>;
  struct Post {
    PostView v;
    std::vector<std::int64_t> comp;
  };

  std::vector<std::int64_t> full_shape(const Post& p) const {
    std::vector<std::int64_t> s = p.comp;
    s.insert(s.end(), {cfg_.nx, cfg_.ny, cfg_.nz});
    return s;
  }

  GridExt grid_ext(double dx) const {
    if (!(dx > 0.0)) throw std::invalid_argument("lattiflow: dx must be > 0");
    GridExt g;
    g.n[0] = cfg_.nx;
    g.n[1] = cfg_.ny;
    g.n[2] = cfg_.nz;
    g.dim = S::dim;
    g.inv_dx = 1.0 / dx;
    return g;
  }

  // Work buffer `key` with c components (reused between calls).
  PostView buffer(const std::string& key, int c) const {
    PostView& b = post_buf_[key];
    if (!b.data() || int(b.extent(0)) != c)
      b = PostView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::post_" + key), c,
                   cfg_.nx, cfg_.ny, cfg_.nz);
    return b;
  }

  static Post make_post(const PostView& v, std::vector<std::int64_t> comp) { return {v, std::move(comp)}; }

  // A user array (DeviceArray) copied into work buffer `key`.
  Post from_array(const DeviceArray& a, const std::string& key) const {
    const int rank = int(a.shape.size());
    const bool ok = (rank == 3 || rank == 4) && int(a.strides.size()) == rank &&
                    a.shape[rank - 3] == cfg_.nx && a.shape[rank - 2] == cfg_.ny &&
                    a.shape[rank - 1] == cfg_.nz && (a.bits == 32 || a.bits == 64);
    if (!ok)
      throw std::invalid_argument("lattiflow: a field array must be float32/float64 of shape (nx, ny, nz) "
                                  "or (c, nx, ny, nz) = (c, " + std::to_string(cfg_.nx) + ", " +
                                  std::to_string(cfg_.ny) + ", " + std::to_string(cfg_.nz) + ")");
    const int nc = rank == 4 ? int(a.shape[0]) : 1;
    if (nc < 1) throw std::invalid_argument("lattiflow: field array has no components");
    const PostView out = buffer(key, nc);
    const std::int64_t s0 = rank == 4 ? a.strides[0] : 0, s1 = a.strides[rank - 3],
                       s2 = a.strides[rank - 2], s3 = a.strides[rank - 1];
    const bool f32 = a.bits == 32;
    const auto read = [=](const void* p, int c, int x, int y, int z) {
      const std::int64_t k = c * s0 + x * s1 + y * s2 + z * s3;
      return f32 ? double(static_cast<const float*>(p)[k]) : static_cast<const double*>(p)[k];
    };
    constexpr bool host_mem = Kokkos::SpaceAccessibility<Kokkos::HostSpace, Mem>::accessible;
    if (a.gpu == !host_mem) {  // the array lives where the kernels run
      const void* p = a.data;
      Kokkos::parallel_for(
          "lattiflow::from_array",
          Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {cfg_.nx, cfg_.ny, cfg_.nz}),
          KOKKOS_LAMBDA(int x, int y, int z) {
            for (int c = 0; c < nc; ++c) {
              const std::int64_t k = c * s0 + x * s1 + y * s2 + z * s3;
              out(c, x, y, z) = f32 ? double(static_cast<const float*>(p)[k])
                                    : static_cast<const double*>(p)[k];
            }
          });
    } else if (!a.gpu) {  // host array, device solver: gather on the host, then copy
      auto h = Kokkos::create_mirror_view(out);
      for (int c = 0; c < nc; ++c)
        for (int x = 0; x < cfg_.nx; ++x)
          for (int y = 0; y < cfg_.ny; ++y)
            for (int z = 0; z < cfg_.nz; ++z) h(c, x, y, z) = read(a.data, c, x, y, z);
      Kokkos::deep_copy(out, h);
    } else {
      throw std::invalid_argument("lattiflow: the field array is in GPU memory but the solver runs "
                                  "on the CPU; copy it to the host first");
    }
    return make_post(out, rank == 4 ? std::vector<std::int64_t>{nc} : std::vector<std::int64_t>{});
  }

  int scalar_index(const std::string& name) const {
    if (name == "scalar") return 0;
    try {
      std::size_t used = 0;
      const int s = std::stoi(name.substr(7), &used);
      if (used == name.size() - 7) return s;
    } catch (const std::exception&) {
    }
    throw std::invalid_argument("lattiflow: bad scalar name '" + name + "' (use scalar:<index>)");
  }

  // The field a FieldRef names (or holds), in a work buffer. key: buffer for an array.
  Post resolve(const FieldRef& fr, double dx, const std::string& key) const {
    if (fr.name.empty()) {
      if (!fr.array.data) throw std::invalid_argument("lattiflow: no field given");
      return from_array(fr.array, key);
    }
    const std::string& n = fr.name;
    const int d = S::dim;
    if (n == "velocity") {
      const PostView b = buffer(n, d);
      if (phase_on_)
        phase_outputs(ScalarView(), ScalarView(), ScalarView(), b);
      else
        with_output_forcing([&](const auto& F) {
          compute_moments<S, Exec>(f_, flags_, table_, F, ScalarView(), b, state_viscosity_,
                                   bc_u_);
        });
      adj_.fix_velocity(b, flags_, cfg_);
      return make_post(b, {d});
    }
    if (n == "density" || n == "pressure") {
      const PostView b = buffer(n, 1);
      if (phase_on_) {
        const ScalarView one(b.data(), cfg_.nx, cfg_.ny, cfg_.nz);
        phase_outputs(ScalarView(), n == "density" ? one : ScalarView(),
                      n == "pressure" ? one : ScalarView(), VectorView());
        return make_post(b, {});
      }
      with_output_forcing([&](const auto& F) {
        compute_moments<S, Exec>(f_, flags_, table_, F,
                                 Kokkos::subview(b, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL),
                                 VectorView(), state_viscosity_);
      });
      if (n == "pressure")
        Kokkos::parallel_for(
            "lattiflow::pressure", Kokkos::RangePolicy<Exec>(0, std::int64_t(b.size())),
            KOKKOS_LAMBDA(std::int64_t k) { b.data()[k] = (b.data()[k] - 1.0) / 3.0; });
      return make_post(b, {});
    }
    if (n == "scalar" || n.rfind("scalar:", 0) == 0) {
      const int s = scalar_index(n);
      const ScalarField& sc = field(s, "post-processing");
      const PostView b = buffer("scalar:" + std::to_string(s), 1);
      compute_scalar<SS, Exec>(sc.h, flags_, table_,
                               Kokkos::subview(b, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL), s,
                               stored_value(s));
      return make_post(b, {});
    }
    if (n.rfind("avg:", 0) == 0) return derived_post("time_average", FieldRef(n.substr(4)), {dx});
    if (n.rfind("rms:", 0) == 0) return derived_post("time_rms", FieldRef(n.substr(4)), {dx});
    return derived_post(n, {}, {dx});
  }

  // A pointwise kernel body(x, y, z) on every cell.
  template <class Body>
  void for_cells(const char* name, const Body& body) const {
    Kokkos::parallel_for(
        name, Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {cfg_.nx, cfg_.ny, cfg_.nz}),
        body);
  }

  Post derived_post(const std::string& q, const FieldRef& fr, const PostOptions& o) const {
    const GridExt g = grid_ext(o.dx);
    const int d = S::dim;
    const std::string key = "q:" + q;
    const FlagView flags = flags_;
    const auto need_vector = [&](const Post& p) {
      if (p.v.extent(0) != std::size_t(d))
        throw std::invalid_argument("lattiflow::" + q + ": needs a vector field (" +
                                    std::to_string(d) + " components)");
    };
    if (q == "value") return resolve(fr, o.dx, "input");
    if (q == "grad" || q == "div" || q == "curl" || q == "laplacian") {
      if (fr.empty()) throw std::invalid_argument("lattiflow::" + q + ": no field given");
      const Post in = resolve(fr, o.dx, "input");
      const int nc = int(in.v.extent(0));
      if (q == "grad") {
        const PostView b = buffer(key, nc * d);
        detail::gradient<Exec>(in.v, flags_, g, b);
        std::vector<std::int64_t> c = in.comp;
        c.push_back(d);
        return make_post(b, c);
      }
      if (q == "laplacian") {
        const PostView b = buffer(key, nc);
        detail::laplacian<Exec>(in.v, flags_, g, b);
        return make_post(b, in.comp);
      }
      need_vector(in);
      if (q == "div") {
        const PostView b = buffer(key, 1);
        detail::divergence<Exec>(in.v, flags_, g, b);
        return make_post(b, {});
      }
      const PostView b = buffer(key, d == 2 ? 1 : 3);
      detail::curl<Exec>(in.v, flags_, g, b);
      return make_post(b, d == 2 ? std::vector<std::int64_t>{} : std::vector<std::int64_t>{3});
    }
    if (q == "thermal_dissipation") {
      const std::string name = fr.name.empty() ? "scalar:0" : fr.name;
      const double kappa = field(scalar_index(name), "thermal_dissipation").diffusivity;
      no_diffusivity_field(scalar_index(name), "thermal_dissipation");
      const PostView T = resolve(FieldRef(name), o.dx, "input").v;
      const PostView b = buffer(key, 1);
      for_fluid_cells<Exec>("lattiflow::thermal_dissipation", b, flags_,
                            KOKKOS_LAMBDA(int x, int y, int z) {
                              double s = 0.0;
                              for (int a = 0; a < g.dim; ++a) {
                                const double t = d1(T, 0, flags, g, x, y, z, a) * g.inv_dx;
                                s += t * t;
                              }
                              b(0, x, y, z) = kappa * s;
                            });
      return make_post(b, {});
    }
    if (q == "buoyancy_flux") {
      const PostView u = resolve(FieldRef("velocity"), o.dx, "input").v;
      const PostView b = buffer(key, 1);
      Kokkos::deep_copy(b, 0.0);
      for (int s = 0; s < int(scalars_.size()); ++s) {
        const double gx = gravity_[0], gy = gravity_[1], gz = gravity_[2];
        const double beta = scalars_[s].expansion, c0 = scalars_[s].reference;
        if (beta == 0.0) continue;
        const PostView C = resolve(FieldRef("scalar:" + std::to_string(s)), o.dx, "input").v;
        for_cells("lattiflow::buoyancy_flux", KOKKOS_LAMBDA(int x, int y, int z) {
          if (is_boundary(flags(x, y, z))) return;
          double gu = gx * u(0, x, y, z) + gy * u(1, x, y, z);
          if (d == 3) gu += gz * u(d - 1, x, y, z);
          b(0, x, y, z) += -beta * (C(0, x, y, z) - c0) * gu;
        });
      }
      return make_post(b, {});
    }
    if (q == "time_average" || q == "time_rms") {
      const int k = averaged_field(fr.name, q.c_str());
      const int off = avg_.offset[k], nc = int(avg_.comps[k].empty() ? 1 : product(avg_.comps[k]));
      if (q == "time_rms" && !avg_.products)
        throw std::logic_error("lattiflow::time_rms: start_averaging(..., products=true) first");
      const PostView b = buffer(key + ":" + fr.name, nc);
      const PostView s1 = avg_.sum1, s2 = avg_.sum2, sh = avg_.shift;
      const double inv = 1.0 / double(avg_.samples);
      const int nk = avg_.nk;
      const bool rms = q == "time_rms";
      for_cells("lattiflow::time_average", KOKKOS_LAMBDA(int x, int y, int z) {
        for (int c = 0; c < nc; ++c) {
          const double m = s1(off + c, x, y, z) * inv;
          if (!rms) {
            b(c, x, y, z) = sh(off + c, x, y, z) + m;
          } else {
            const double v = s2(pair_index(off + c, off + c, nk), x, y, z) * inv - m * m;
            b(c, x, y, z) = Kokkos::sqrt(v > 0.0 ? v : 0.0);
          }
        }
      });
      return make_post(b, avg_.comps[k]);
    }
    if (q == "reynolds_stress") return covariance("velocity", "velocity");
    if (q == "stream_function") {
      if (d != 2) throw std::invalid_argument("lattiflow::stream_function: 2D only");
      const Post u = fr.empty() ? resolve(FieldRef("velocity"), o.dx, "input") : resolve(fr, o.dx, "input");
      need_vector(u);
      const PostView b = buffer(key, 1);
      detail::stream_function<Exec>(u.v, o.dx, buffer("q:psi_work", 2), b);
      return make_post(b, {});
    }
    if (q == "dissipation" || q == "wall_shear_stress" || o.method == "moments") no_phase(q);
    if (q == "strain_rate" || q == "dissipation") {
      if (o.method != "fd" && o.method != "moments")
        throw std::invalid_argument("lattiflow::" + q + ": method must be 'fd' or 'moments'");
      if (o.method == "moments") {
        if (!fr.empty())
          throw std::invalid_argument("lattiflow::" + q + ": method 'moments' is for the solver's own flow");
        if (has_viscosity())
          throw std::logic_error("lattiflow::" + q + ": method 'moments' does not support a viscosity per "
                                 "cell (set_viscosity) yet; use method 'fd'");
        const PostView sr = buffer("q:strain_rate_moments", d * d);
        with_rotation(forcing(), rot_, [&](const auto& F) {
          strain_rate_moments<S, Exec>(f_, flags_, table_, F, link_row_, link_q_,
                                       1.0 / double(omega_), cfg_.smagorinsky * cfg_.smagorinsky, sr,
                                       cfg_.collision == Collision::MRT ? mrt_bulk_tau<S>() : 0.0,
                                       bc_u_, first_order());
        });
        if (q == "strain_rate") return make_post(sr, {d, d});
        const PostView b = buffer(key, 1);
        const double nu = viscosity();
        for_cells("lattiflow::dissipation_moments", KOKKOS_LAMBDA(int x, int y, int z) {
          double s = 0.0;
          for (int c = 0; c < d * d; ++c) s += sr(c, x, y, z) * sr(c, x, y, z);
          b(0, x, y, z) = 2.0 * nu * s;
        });
        return make_post(b, {});
      }
    }
    // quantities of the velocity gradient
    const Post u = fr.empty() ? resolve(FieldRef("velocity"), o.dx, "input") : resolve(fr, o.dx, "input");
    if (q == "kinetic_energy_density") {
      need_vector(u);
      const PostView b = buffer(key, 1);
      const PostView uv = u.v;
      for_fluid_cells<Exec>("lattiflow::kinetic_energy_density", b, flags_,
                            KOKKOS_LAMBDA(int x, int y, int z) {
                              double s = 0.0;
                              for (int c = 0; c < g.dim; ++c) s += uv(c, x, y, z) * uv(c, x, y, z);
                              b(0, x, y, z) = 0.5 * s;
                            });
      return make_post(b, {});
    }
    need_vector(u);
    if (q == "vorticity" || q == "enstrophy_density") {
      const PostView w = buffer(fr.name == "vorticity" ? "q:vorticity_of" : "q:vorticity",
                                d == 2 ? 1 : 3);
      detail::curl<Exec>(u.v, flags_, g, w);
      if (q == "vorticity")
        return make_post(w, d == 2 ? std::vector<std::int64_t>{} : std::vector<std::int64_t>{3});
      const PostView b = buffer(key, 1);
      const int nw = int(w.extent(0));
      for_cells("lattiflow::enstrophy_density", KOKKOS_LAMBDA(int x, int y, int z) {
        double s = 0.0;
        for (int c = 0; c < nw; ++c) s += w(c, x, y, z) * w(c, x, y, z);
        b(0, x, y, z) = 0.5 * s;
      });
      return make_post(b, {});
    }
    if (q == "wall_shear_stress") {
      const PostView rho = resolve(FieldRef("density"), o.dx, "input").v;
      const PostView b = buffer(key, d);
      wall_shear<Exec>(u.v, rho, flags_, table_, g, has_viscosity() ? 1.0 : viscosity(), b);
      if (has_viscosity()) times_viscosity(b);
      return make_post(b, {d});
    }
    struct Entry {
      const char* name;
      GradQuantity kind;
    };
    static const Entry table[] = {{"strain_rate", GradQuantity::StrainRate},
                                  {"dissipation", GradQuantity::Dissipation},
                                  {"q_criterion", GradQuantity::Q},
                                  {"lambda2", GradQuantity::Lambda2},
                                  {"liutex", GradQuantity::Liutex},
                                  {"liutex_magnitude", GradQuantity::LiutexMag},
                                  {"omega_criterion", GradQuantity::OmegaParts},
                                  {"liutex_omega", GradQuantity::LiutexOmegaParts},
                                  {"delta_criterion", GradQuantity::Delta}};
    for (const Entry& e : table) {
      if (q != e.name) continue;
      if (e.kind == GradQuantity::Lambda2 && d != 3)
        throw std::invalid_argument("lattiflow::lambda2: 3D only (use q_criterion in 2D)");
      const int nc = grad_quantity_components(e.kind, d);
      const bool ratio = e.kind == GradQuantity::OmegaParts || e.kind == GradQuantity::LiutexOmegaParts;
      const PostView b = buffer(ratio ? key + ":parts" : key, nc);
      const bool per_cell = e.kind == GradQuantity::Dissipation && has_viscosity();
      gradient_quantity<Exec>(e.kind, u.v, flags_, g, per_cell ? 1.0 : viscosity(), b);
      if (per_cell) times_viscosity(b);
      if (ratio) {
        const PostView r = buffer(key, 1);
        omega_ratio<Exec>(b, e.kind == GradQuantity::OmegaParts ? 1 : 0, flags_, r);
        return make_post(r, {});
      }
      if (e.kind == GradQuantity::StrainRate) return make_post(b, {d, d});
      if (e.kind == GradQuantity::Liutex && d == 3) return make_post(b, {3});
      return make_post(b, {});
    }
    throw std::invalid_argument(
        "lattiflow: unknown quantity '" + q +
        "' (value, grad, div, curl, laplacian, vorticity, strain_rate, dissipation, q_criterion, "
        "lambda2, liutex, liutex_magnitude, omega_criterion, liutex_omega, delta_criterion, "
        "kinetic_energy_density, enstrophy_density, wall_shear_stress, stream_function, "
        "thermal_dissipation, buoyancy_flux, time_average, time_rms, reynolds_stress, "
        "velocity, density, pressure, scalar:<s>, avg:<name>, rms:<name>)");
  }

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

  int averaged_field(const std::string& name, const char* what) const {
    if (avg_.samples == 0)
      throw std::logic_error(std::string("lattiflow::") + what + ": no samples yet (start_averaging, then run)");
    for (int k = 0; k < int(avg_.fields.size()); ++k)
      if (avg_.fields[k] == name) return k;
    throw std::invalid_argument(std::string("lattiflow::") + what + ": '" + name +
                                "' is not averaged (see start_averaging)");
  }

  Post covariance(const std::string& a, const std::string& b) const {
    const int ka = averaged_field(a, "time_covariance"), kb = averaged_field(b, "time_covariance");
    if (!avg_.products)
      throw std::logic_error("lattiflow::time_covariance: start_averaging(..., products=true) first");
    const int oa = avg_.offset[ka], ob = avg_.offset[kb];
    const int na = int(product(avg_.comps[ka])), nb = int(product(avg_.comps[kb]));
    const PostView out = buffer("q:covariance", na * nb);
    const PostView s1 = avg_.sum1, s2 = avg_.sum2;
    const double inv = 1.0 / double(avg_.samples);
    const int nk = avg_.nk;
    for_cells("lattiflow::time_covariance", KOKKOS_LAMBDA(int x, int y, int z) {
      for (int i = 0; i < na; ++i)
        for (int j = 0; j < nb; ++j)
          out(i * nb + j, x, y, z) = s2(pair_index(oa + i, ob + j, nk), x, y, z) * inv -
                                     s1(oa + i, x, y, z) * inv * s1(ob + j, x, y, z) * inv;
    });
    std::vector<std::int64_t> c = avg_.comps[ka];
    c.insert(c.end(), avg_.comps[kb].begin(), avg_.comps[kb].end());
    return make_post(out, c);
  }

  void accumulate_average() {
    for (int k = 0; k < int(avg_.fields.size()); ++k) {
      const Post p = resolve(FieldRef(avg_.fields[k]), 1.0, "input");
      const int off = avg_.offset[k];
      Kokkos::deep_copy(Kokkos::subview(avg_.work, std::make_pair(off, off + int(p.v.extent(0))),
                                        Kokkos::ALL, Kokkos::ALL, Kokkos::ALL),
                        p.v);
    }
    if (avg_.samples == 0) Kokkos::deep_copy(avg_.shift, avg_.work);
    accumulate_samples<Exec>(avg_.work, avg_.shift, avg_.sum1, avg_.sum2, avg_.products);
    ++avg_.samples;
  }

  // advance() plus a time-average sample after every `every` steps (counted
  // across calls). With averaging off it is exactly advance().
  void advance_sampled(int steps) {
    if (!avg_.on) {
      advance(steps);
      return;
    }
    while (steps > 0) {
      const int k = std::min(steps, avg_.every - avg_.phase);
      advance(k);
      steps -= k;
      avg_.phase += k;
      if (avg_.phase == avg_.every) {
        accumulate_average();
        avg_.phase = 0;
      }
    }
  }

  mutable std::map<std::string, PostView> post_buf_;  // work buffers by name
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
                                   const std::vector<double>& dscalar_boundary) const override {
    if (!scalars_.empty())
      return sadj_.tangent(adjoint_flow(true), scalar_flow(), adj_, v, dalpha, dboundary, part, ddiffusivity,
                           dscalar_boundary);
    return adj_.tangent(adjoint_flow(), v, dalpha, dboundary, part);
  }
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
  ScalarFlow<FView, CView> scalar_flow() const {
    no_fv_scalars("adjoint", "the adjoint, tangent or ECS steps");
    ScalarFlow<FView, CView> sf;
    sf.n = int(scalars_.size());
    double f[3] = {force_[0], force_[1], force_[2]};
    const bool gravity = gravity_[0] != 0.0 || gravity_[1] != 0.0 || gravity_[2] != 0.0;
    for (int s = 0; s < sf.n; ++s) {
      const ScalarField& sc = scalars_[s];
      sf.h[s] = sc.h;
      sf.h_next[s] = sc.h_next;
      sf.c[s] = sc.c;
      sf.diffusivity[s] = sc.diffusivity;
      if (!gravity || sc.expansion == 0.0) continue;
      sf.buoy.nb = s + 1;
      for (int k = 0; k < 3; ++k) {
        const double b = -gravity_[k] * sc.expansion;
        sf.buoy.b[s][k] = double(Real(b));  // as the kernels see it
        f[k] -= b * sc.reference;
      }
    }
    for (int k = 0; k < 3; ++k) sf.buoy.fb[k] = double(Real(f[k]));
    return sf;
  }

  // with_scalars: the scalar adjoint handles them (else they are rejected);
  // shape: the shape engine handles shape markers / links (shape_adjoint.hpp).
  AdjointFlow<FView, FlagView, TableView> adjoint_flow(bool with_scalars = false, bool shape = false) const {
    std::string no;
    if (kCorrectedEquilibrium<S>) no = "the corrected equilibrium (Config::equilibrium)";
    else if (first_order()) no = "the first-order force term (Config::forcing)";
    else if (phase_on_) no = "a phase field";
    else if (sponge_sig_.data() != nullptr) no = "sponge layers (set_sponge)";
    else if (rot_.data() != nullptr)
      no = "a rotation that differs from plane to plane (set_rotation_profile, a Stokes drift)";
    else if (force_field_[0].data() != nullptr) no = "a body force per cell (set_body_force_field)";
    else if (any_source()) no = "scalar source terms (set_scalar_source) and reactions (set_reaction)";
    else if (has_viscosity()) no = "a viscosity per cell (set_viscosity)";
    else if (!shape && shape_.active()) no = "shape markers or links (use the shape_* functions)";
    else if (!scalars_.empty() && !with_scalars) no = "scalars";
    else if (!ibm_.empty()) no = "immersed bodies (IBM)";
    else if (pm_.active()) no = "moving porous shapes";
    else if (!link_rows_.empty()) no = "interpolated walls (use WallMethod::Staircase)";
    else if (cfg_.smagorinsky != 0.0) no = "the Smagorinsky model";
    else if (cfg_.collision == Collision::MRT) no = "MRT (use BGK or TRT)";
    else if (cfg_.collision == Collision::HRR) no = "HRR (use BGK or TRT)";
    for (CellId id : ids_host_) {
      if (no.empty() && id >= kFirstPorousId) no = "porous zones (use set_brinkman)";
      if (no.empty() && is_boundary(id) && table_host_(id).type == kBcOutflow)
        no = "Outflow boundaries (use a Pressure outlet)";
      if (no.empty() && is_boundary(id)) no = adjoint_unsupported_bc(table_host_(id));
      for (std::size_t s = 0; no.empty() && with_scalars && is_boundary(id) && s < scalars_.size(); ++s)
        if (table_host_(id).scalar_type[s] == kScFlux || table_host_(id).scalar_type[s] == kScRobin)
          no = "Flux / Robin scalar boundaries";
    }
    return {f_, flags_, table_, table_host_, &ids_host_, cfg_, {force_[0], force_[1], force_[2]}, no};
  }
  AdjointEngine<S, Exec, Real> adj_;
  ScalarAdjointEngine<S, SS, Exec, Real> sadj_;
  ShapeEngine<S, Exec, Real> shape_;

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
      interpolated_.insert(id);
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
    near_known_ = fv_rules_known_ = false;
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
    FView h, h_next;  // finite-volume scalar: no populations (extent 0 in the last index)
    CView c;  // value per cell, kept up to date for buoyant scalars
    // Finite-volume scalars (weno_scalar.hpp): c is the value, c_mid the
    // buoyancy of the window being run, extrapolated to its middle (fv_midpoint).
    bool fv = false;
    ScalarScheme scheme = ScalarScheme::Lattice;
    CView c_mid;
    CView c_prev;            // the values one window ago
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
    CView buoyancy[3];        // set_buoyancy_field, or empty
    double buoyancy_reference = 0.0;
  };

  // Scalar s has a source term or is relaxed by the sponge: its value is
  // C = sum_i h_i + Q/2 and is kept per cell in ScalarField::c (scalar.hpp).
  bool source_on(int s) const {
    const ScalarField& sc = scalars_[s];
    return sc.rate != 0.0 || sc.g[0] != 0.0 || sc.g[1] != 0.0 || sc.g[2] != 0.0 ||
           sc.q.data() != nullptr || (sponge_sig_.data() != nullptr && sc.relax) ||
           in_reaction(s) || names(viscosity_formula_, s) || sc.buoyancy[0].data() != nullptr ||
           std::any_of(force_formula_.begin(), force_formula_.end(),
                       [&](const Formula& f) { return names(f, s); });
  }
  bool any_reaction() const {
    for (const ScalarField& sc : scalars_)
      if (!sc.reaction.op.empty()) return true;
    return false;
  }
  // Entry j of a formula names a scalar in value[j].
  static bool reads(const Formula& r, std::size_t j) {
    return r.op[j] == Formula::Scalar || r.op[j] >= Formula::Decay ||
           (j >= 2 && r.op[j - 2] == Formula::SecondOrder);
  }
  // Scalar s reacts, or a reaction reads its value.
  bool in_reaction(int s) const {
    if (!scalars_[s].reaction.op.empty()) return true;
    for (const ScalarField& sc : scalars_)
      if (names(sc.reaction, s)) return true;
    return false;
  }
  // The formula reads the value of scalar s.
  static bool names(const Formula& r, int s) {
    for (std::size_t j = 0; j < r.op.size(); ++j)
      if (reads(r, j) && int(r.value[j]) == s) return true;
    return false;
  }
  // A formula that every cell can evaluate: known operations, the stack within its limits.
  static constexpr int kReadsTime = 1, kReadsShearRate = 2, kReadsVelocity = 4;  // next to x and C
  void check_formula(const Formula& r, const char* what, int more) const {
    const auto bad = [&](const std::string& why) {
      throw std::invalid_argument(std::string("lattiflow::") + what + ": " + why);
    };
    if (r.op.size() != r.value.size()) bad("op and value need the same length");
    const auto scalar = [&](std::size_t j) {
      const double v = r.value[j];
      if (!(v >= 0 && v < double(scalars_.size())) || v != std::floor(v))
        bad("the formula reads scalar " + std::to_string(v) + ", there are " +
            std::to_string(scalars_.size()));
    };
    int t = 0;
    for (std::size_t j = 0; j < r.op.size(); ++j) {
      const int o = r.op[j];
      int need = 0;
      if (o < 0 || o > Formula::SecondOrder) bad("unknown operation " + std::to_string(o));
      if (o == Formula::Time && !(more & kReadsTime)) bad("the formula cannot read the time");
      if (o == Formula::ShearRate && !(more & kReadsShearRate)) bad("the formula cannot read the shear rate");
      if (o >= Formula::VelocityX && o <= Formula::VelocityZ && !(more & kReadsVelocity))
        bad("the formula cannot read the velocity");
      if (o >= Formula::Decay) {  // a ready law and its constants
        const std::size_t k = o == Formula::Decay ? 1 : 2;
        if (j + k >= r.op.size()) bad("a ready law without its constants");
        for (std::size_t i = 1; i <= k; ++i)
          if (r.op[j + i] != Formula::Constant) bad("a ready law without its constants");
        scalar(j);
        if (o == Formula::SecondOrder) scalar(j + 2);
        j += k;
        ++t;
      } else if (o <= Formula::Scalar) {
        if (o == Formula::Scalar) scalar(j);
        ++t;
      } else {
        need = o == Formula::Where ? 3 : o <= Formula::LessEqual ? 2 : 1;
        if (t < need) bad("an operation without its arguments");
        t -= need - 1;
      }
      if (t > kMaxFormulaStack) bad("the formula is nested too deeply");
    }
    if (!r.op.empty() && t != 1) bad("the formula must leave one value");
  }
  // The reactions as passed to the kernels.
  Reactions<Real> reactions() const {
    Reactions<Real> k;
    int n = 0;
    for (int s = 0; s < kMaxScalars; ++s) {
      k.begin[s] = short(n);
      if (s >= int(scalars_.size())) continue;
      const Formula& r = scalars_[s].reaction;
      for (std::size_t j = 0; j < r.op.size(); ++j, ++n) {
        k.op[n] = static_cast<signed char>(r.op[j]);
        k.val[n] = Real(r.value[j]);
        if (reads(r, j) && int(r.value[j]) != s) k.mixed = true;
      }
    }
    k.begin[kMaxScalars] = short(n);
    return k;
  }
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
  bool any_stress() const {
    for (int id = 0; id < kMaxBoundaryIds; ++id) {
      const BcEntry<Real>& b = table_host_(id);
      if (b.sx != Real(0) || b.sy != Real(0) || b.sz != Real(0)) return true;
    }
    return false;
  }
  // The per-cell value of a scalar with a source term or of a finite-volume
  // scalar (for the outputs), else empty.
  CView stored_value(int s) const {
    return scalars_[s].fv || source_on(s) ? scalars_[s].c : CView();
  }

  // The source terms as passed to the kernels.
  ScalarSourcesT sources() const {
    ScalarSourcesT src;
    for (int s = 0; s < int(scalars_.size()); ++s) {
      const ScalarField& sc = scalars_[s];
      src.on[s] = source_on(s);
      src.rate[s] = Real(sc.rate);
      for (int k = 0; k < 3; ++k) src.g[s][k] = Real(sc.g[k]);
      src.q[s] = sc.q;
      src.relax[s] = sponge_sig_.data() != nullptr && sc.relax;
      src.target[s] = Real(sc.target);
      src.tf[s] = sc.target_field;
    }
    src.sig = sponge_sig_;
    return src;
  }

  // C = sum_i h_i per cell of a scalar without a source term, into its c.
  void refresh_value(int s) {
    if (scalars_[s].fv) return;  // c is the value
    compute_scalar<SS, Exec>(scalars_[s].h, flags_, table_, scalars_[s].c, s, CView());
  }

  // Runs change(), which alters values or reactions of the scalars, and keeps the stored
  // populations at sum_i h_i = C + Q/2 with the reaction part of Q. change() has filled the
  // populations of scalar `fresh` anew, without a reaction (kNoScalar: of none, kAllScalars).
  static constexpr int kNoScalar = -1, kAllScalars = -2;
  template <class Change>
  void with_reactions(int fresh, const Change& change) {
    std::array<CView, kMaxScalars> before;
    for (int s = 0; s < int(scalars_.size()); ++s)
      if (!scalars_[s].reaction.op.empty() && s != fresh && fresh != kAllScalars)
        before[s] = reaction_rate(s);
    change();
    for (int s = 0; s < int(scalars_.size()); ++s) {
      const CView after = scalars_[s].reaction.op.empty() ? CView() : reaction_rate(s);
      if (before[s].data() == nullptr && after.data() == nullptr) continue;
      with_output_forcing([&](const auto& F) {
        shift_reaction<S, SS, Exec>(scalars_[s].h, f_, flags_, table_, F, state_viscosity_, before[s],
                                    after);
      });
    }
  }

  // Every scalar at its present values, in equilibrium with the velocity of f_ (a new
  // initial state of the flow).
  void refill_scalars() {
    with_reactions(kAllScalars, [&] { fill_scalars_again(); });
    Kokkos::fence();
  }
  void fill_scalars_again() {
    ScalarView v;
    for (int s = 0; s < int(scalars_.size()); ++s) {
      ScalarField& sc = scalars_[s];
      if (sc.fv) continue;  // no populations
      if (!v.data()) v = ScalarView("lattiflow::scalar_values", cfg_.nx, cfg_.ny, cfg_.nz);
      compute_scalar<SS, Exec>(sc.h, flags_, table_, v, s, stored_value(s));
      with_output_forcing([&](const auto& F) {
        fill_scalar<S, SS, Exec>(sc.h, sc.h_next, sc.c, f_, flags_, table_, F,
                                 state_viscosity_, v, 0.0, sources(), s, adj_.state_alpha());
      });
    }
    Kokkos::fence();
  }

  // Keep the value of scalar s when its source changes (fields.hpp).
  void shift_source(int s, const ScalarSourcesT& before, const ScalarSourcesT& after) {
    if ((!before.on[s] && !after.on[s]) || scalars_[s].fv) return;
    with_output_forcing([&](const auto& F) {
      shift_scalar_source<S, SS, Exec>(scalars_[s].h, scalars_[s].c, f_, flags_, table_,
                                       F, state_viscosity_, before, after, s);
    });
  }

  // A host array (nx, ny, nz), C order, as a per-cell view of the kernels.
  CView to_cells(const double* values, const char* label) const {
    HostScalar hv(const_cast<double*>(values), cfg_.nx, cfg_.ny, cfg_.nz);
    auto dv = Kokkos::create_mirror_view_and_copy(Mem(), hv);
    return cells_from<Real, CView, Exec>(dv, cfg_.nx, cfg_.ny, cfg_.nz, label);
  }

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
    for (int s = 0; s < F.n; ++s) F.c[s] = buoyant_value(s);
    for (int k = 0; k < 3; ++k) {
      F.f[k] = Real(f[k]);
      F.ff[k] = force_field_[k];
    }
    if (!ibm_.empty() || pm_.active()) {
      F.ibm = true;
      for (int k = 0; k < 3; ++k) F.ib[k] = ib_field_[k];
    }
    if (sponge_sig_.data() != nullptr) {
      F.sponge = true;
      F.sig = sponge_sig_;
      for (int k = 0; k < 6; ++k) F.w[k] = Real(sponge_w_[k]);
      for (int k = 0; k < 3; ++k) {
        F.ut[k] = Real(sponge_u_[k]);
        F.utf[k] = sponge_uf_[k];
      }
    }
    if (rot_.data() != nullptr && F.sponge)  // the target of ForcingRot (update_rotation_target)
      for (int k = 0; k < 3; ++k) {
        F.ut[k] = Real(0);
        F.utf[k] = rot_ut_[k];
      }
    return F;
  }

  // A sponge with the same rate in every direction and no rotation of its own.
  static bool plain_sponge(const std::array<double, 3>& directions,
                           const std::array<double, 3>& rotation) {
    for (int k = 0; k < 3; ++k)
      if ((k < S::dim && directions[k] != 1.0) || rotation[k] != 0.0) return false;
    return true;
  }

  // ---- force and sources from a formula (force_formula.hpp) ------------------------
  bool has_force_formula() const {
    return !force_formula_.empty() ||
           std::any_of(scalars_.begin(), scalars_.end(),
                       [](const ScalarField& sc) { return sc.buoyancy[0].data() != nullptr; });
  }
  // The force depends on the state of the flow.
  bool force_reads_flow() const {
    for (const Formula& f : force_formula_)
      for (int o : f.op)
        if (o >= Formula::VelocityX && o <= Formula::Scalar) return true;
    return std::any_of(scalars_.begin(), scalars_.end(),
                       [](const ScalarField& sc) { return sc.buoyancy[0].data() != nullptr; });
  }
  [[noreturn]] static void no_fv_force(const char* what) {
    throw std::logic_error(std::string("lattiflow::") + what + ": finite-volume scalars "
                           "(ScalarScheme::Weno5, Muscl, ...) are not supported yet");
  }
  // set() changes the formula or the buoyancy fields. The state keeps the views of its own force.
  template <class Set>
  void change_force(const Set& set) {
    const bool before = has_force_formula();
    for (int s = 0; s < int(scalars_.size()); ++s)  // the values that the force reads
      if (!source_on(s)) refresh_value(s);
    set();
    const bool now = has_force_formula();
    for (int k = 0; k < S::dim; ++k) {
      if (!now) force_field_[k] = force_base_[k];
      else if (!before) force_field_[k] = CView("lattiflow::body_force", cfg_.nx, cfg_.ny, cfg_.nz);
      if (!force_reads_flow()) force_prev_[k] = CView();
      else if (!force_prev_[k].data()) force_prev_[k] = CView("lattiflow::body_force_prev", cfg_.nx, cfg_.ny, cfg_.nz);
    }
    force_prev_known_ = false;
    Kokkos::fence();
  }
  // The force for the step that ends at `time`; last: the force of the step before.
  void update_force(const ForcingT& last, const RotView& rot, double time) {
    const bool in_double = std::any_of(force_formula_.begin(), force_formula_.end(), [](const Formula& f) {
      return std::find(f.op.begin(), f.op.end(), int(Formula::Time)) != f.op.end();
    });
    with_rotation(last, rot, [&](const auto& F) {
      if (in_double) fill_force<double>(F, time);
      else fill_force<Real>(F, time);
    });
    force_prev_known_ = true;
  }
  template <class T, class Force>
  void fill_force(const Force& last, double time) {
    ForceFill<S, T, FView, CView, FlagView, TableView, Force> k;
    for (int c = 0; c < int(force_formula_.size()); ++c) k.formula[c] = Program<T>(force_formula_[c]);
    k.time = time;
    k.flow = force_reads_flow();
    k.velocity = std::any_of(force_formula_.begin(), force_formula_.end(), [](const Formula& g) {
      return std::any_of(g.op.begin(), g.op.end(),
                         [](int o) { return o >= Formula::VelocityX && o <= Formula::VelocityZ; });
    });
    k.extrapolate = k.flow && force_prev_known_;
    k.f = f_;
    k.flags = flags_;
    k.table = table_;
    k.last = last;
    k.nu = state_viscosity_;
    k.n = int(scalars_.size());
    for (int s = 0; s < k.n; ++s) {
      k.c[s] = scalars_[s].c;
      k.reference[s] = scalars_[s].buoyancy_reference;
      for (int c = 0; c < S::dim; ++c) k.b[s][c] = scalars_[s].buoyancy[c];
    }
    for (int c = 0; c < S::dim; ++c) {
      k.base[c] = force_base_[c];
      k.force[c] = force_field_[c];
      k.prev[c] = force_prev_[c];
    }
    k.nx = cfg_.nx, k.ny = cfg_.ny, k.nz = cfg_.nz;
    Kokkos::parallel_for("lattiflow::force_formula",
                         Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, cells_), k);
  }
  // Source of the scalars with a formula at `time`.
  void fill_sources(double time) {
    for (const ScalarField& sc : scalars_)
      if (!sc.q_formula.op.empty())
        Kokkos::parallel_for("lattiflow::source_formula",
                             Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, cells_),
                             SourceFill<double, CView, FlagView>{Program<double>(sc.q_formula), time, flags_,
                                                                 sc.q, cfg_.nx, cfg_.ny, cfg_.nz});
  }
  // A new state at time 0: fill(F) with the force F of that state. The velocity of a first fill gives
  // the force of the formula, the second one holds half of it.
  template <class Fill>
  void fill_state(const Fill& fill) {
    with_rotation(state_forcing_, state_rot_, fill);
    if (has_force_formula()) {
      force_prev_known_ = false;
      update_force(state_forcing_, state_rot_, 0.0);
      with_rotation(state_forcing_, state_rot_, fill);
    }
    fill_sources(0.0);
  }

  // ---- viscosity per cell (viscosity.hpp) ----------------------------------------
  bool has_viscosity() const { return !viscosity_formula_.op.empty(); }
  void check_viscosity_support(const char* what) const {
    const char* no = nullptr;
    if (cfg_.smagorinsky != 0.0) no = "the Smagorinsky model (LES)";
    else if (cfg_.collision == Collision::HRR) no = "the HRR collision";
    else if (phase_on_) no = "two fluids (a phase field)";
    else if (any_fv()) no = "finite-volume scalars (ScalarScheme::Weno5, Muscl, ...)";
    else if (pm_.active() || next_porous_ > kFirstPorousId) no = "porous zones and porous shapes";
    else if (shape_.active() || adj_.active() || sadj_.active()) no = "the adjoint";
    if (no)
      throw std::logic_error(std::string("lattiflow::") + what + ": a viscosity per cell "
                             "(set_viscosity) cannot be combined with " + no + " yet");
  }
  ViscosityFill<Real, CView, FlagView> viscosity_fill() const {
    if (nu_shear_.data() != nullptr && !shear_known_) shear_of_velocity();
    ViscosityFill<Real, CView, FlagView> k{Program<Real>(viscosity_formula_), Real(nu_lowest_),
                                           Real(nu_highest_), omega_, flags_, {}, nu_shear_, nu_rate_,
                                           cfg_.nx, cfg_.ny, cfg_.nz};
    for (int s = 0; s < int(scalars_.size()); ++s) k.c[s] = scalars_[s].c;
    return k;
  }
  void update_viscosity() const {
    Kokkos::parallel_for("lattiflow::viscosity",
                         Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, cells_),
                         viscosity_fill());
  }

 public:  // CUDA lambdas need a public enclosing function
  // The shear rate of the velocity field, for the first step from a new state: f is then an
  // equilibrium and holds no stress.
  void shear_of_velocity() const {
    constexpr int d = S::dim;
    const PostView u = resolve(FieldRef("velocity"), 1.0, "start_shear").v;
    const PostView sr = buffer("q:start_shear", d * d);
    gradient_quantity<Exec>(GradQuantity::StrainRate, u, flags_, grid_ext(1.0), 1.0, sr);
    const CView shear = nu_shear_;
    for_cells("lattiflow::start_shear", KOKKOS_LAMBDA(int x, int y, int z) {
      double s = 0.0;
      for (int c = 0; c < d * d; ++c) s += sr(c, x, y, z) * sr(c, x, y, z);
      shear(x, y, z) = Real(Kokkos::sqrt(2.0 * s));
    });
    shear_known_ = true;
  }
  // b(c, x, y, z) times the viscosity of the cell now.
  void times_viscosity(const PostView& b) const {
    if (!nu_fixed_) update_viscosity();
    const CView rate = nu_rate_;
    const int n = int(b.extent(0));
    for_cells("lattiflow::times_viscosity", KOKKOS_LAMBDA(int x, int y, int z) {
      const double nu = (1.0 / double(rate(x, y, z)) - 0.5) / 3.0;
      for (int c = 0; c < n; ++c) b(c, x, y, z) *= nu;
    });
  }
  // The rate of the reaction of scalar s at the stored values.
  CView reaction_rate(int s) const {
    const Reactions<Real> react = reactions();
    CView out("lattiflow::reaction", cfg_.nx, cfg_.ny, cfg_.nz);
    const int n = int(scalars_.size()), nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    Kokkos::Array<CView, kMaxScalars> cs;
    for (int k = 0; k < n; ++k) cs[k] = scalars_[k].c;
    Kokkos::parallel_for(
        "lattiflow::reaction_rate",
        Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, index_t(nx) * ny * nz),
        KOKKOS_LAMBDA(const index_t idx) {
          int x, y, z;
          cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
          Real v[kMaxScalars];
          for (int k = 0; k < kMaxScalars; ++k) v[k] = k < n ? Real(cs[k](x, y, z)) : Real(0);
          out(x, y, z) = react.rate(s, x, y, z, [&](int k) { return v[k]; });
        });
    return out;
  }
  // Sponge layer together with a rotation per plane (ForcingRot): the kernels relax u to the
  // velocity ut' at which the two forces cancel, s ut' + Omega x ut' = s ut, which is
  //   ut' = (s^2 ut + (Omega . ut) Omega - s Omega x ut) / (s^2 + |Omega|^2)
  // where the rate s > 0, and 0 elsewhere. Stored per cell in rot_ut_ (new views: the state
  // of the outputs keeps the old ones); left empty when the target ut is zero everywhere.
  void update_rotation_target() {
    for (auto& v : rot_ut_) v = CView();
    if (rot_.data() == nullptr || sponge_sig_.data() == nullptr) return;
    const bool field = sponge_uf_[0].data() != nullptr;
    if (!field && sponge_u_[0] == 0.0 && sponge_u_[1] == 0.0 && sponge_u_[2] == 0.0) return;
    for (auto& v : rot_ut_) v = CView("lattiflow::sponge_u", cfg_.nx, cfg_.ny, cfg_.nz);
    const CView sig = sponge_sig_, u0 = sponge_uf_[0], u1 = sponge_uf_[1], u2 = sponge_uf_[2];
    const CView o0 = rot_ut_[0], o1 = rot_ut_[1], o2 = rot_ut_[2];
    const RotView rot = rot_;
    const double c0 = sponge_u_[0], c1 = sponge_u_[1], c2 = sponge_u_[2];
    Kokkos::parallel_for(
        "lattiflow::rotation_target",
        Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {cfg_.nx, cfg_.ny, cfg_.nz}),
        KOKKOS_LAMBDA(const int x, const int y, const int z) {
          const double s = double(sig(x, y, z));
          if (!(s > 0.0)) return;
          const double t[3] = {field ? double(u0(x, y, z)) : c0, field ? double(u1(x, y, z)) : c1,
                               field ? double(u2(x, y, z)) : c2};
          const double r = double(rot(z, 0));
          const double w[3] = {r * double(rot(z, 1)), r * double(rot(z, 2)), r * double(rot(z, 3))};
          const double wt = w[0] * t[0] + w[1] * t[1] + w[2] * t[2];
          const double inv = 1.0 / (s * s + w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
          o0(x, y, z) = Real(inv * (s * s * t[0] + wt * w[0] - s * (w[1] * t[2] - w[2] * t[1])));
          o1(x, y, z) = Real(inv * (s * s * t[1] + wt * w[1] - s * (w[2] * t[0] - w[0] * t[2])));
          o2(x, y, z) = Real(inv * (s * s * t[2] + wt * w[2] - s * (w[0] * t[1] - w[1] * t[0])));
        });
  }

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

  // The time loop (docs/algorithms/time_step.md). One step:
  //   1. IBM force of the immersed bodies          ibm_forcing()
  //   2. stream, boundaries, moments, collision and scalars of every cell,
  //      in one fused pass                         stream_collide()
  //   3. swap the buffers: f* at t + 1 becomes the input of the next step
  //   4. move the immersed bodies                  ibm_move()
  // Sources: a body force per cell, a sponge layer, scalar source terms or a stress on a
  // boundary are set (their own kernels).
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
    }
  }

  // Steps 1 - 5 of time_step.hpp on every cell: f_ (time t) -> f_next_ (t + 1).
  // Defined in solver_advance.hpp, compiled in units of their own.
  // Force: ForcingT, or ForcingRotT with a rotation per plane.
  template <bool General, bool Scalars, bool Sources, class Model, class Force>
  void stream_collide(const Force& F, const Model& model);
  // React: with the reactions of the scalars (ScalarSet)
  template <bool General, bool Scalars, bool Sources, bool React, class Model, class Force>
  void stream_collide_set(const Force& F, const Model& model);

  void swap_buffers() {
    std::swap(f_, f_next_);
    for (auto& sc : scalars_) std::swap(sc.h, sc.h_next);
  }

  // run() without the fences and the bookkeeping of finish_run().
  void advance(int steps) {
    if (any_fv())
      advance_fv(steps);
    else
      advance_flow(steps);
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
    if (has_force_formula() && steps > 0)  // the first step: with the force of the state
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
      else
        run_phase_steps(steps, model);
      return;
    }
    // The kernels step the lattice scalars. Of a finite-volume scalar they read only the buoyancy,
    // which is part of the force: alone it takes the kernels without scalars.
    bool scalars = false, source = false;
    for (int s = 0; s < int(scalars_.size()); ++s)
      if (!scalars_[s].fv) scalars = true, source = source || source_on(s);
    const bool general = has_boundaries_ || scalars || any_force() || forcing().n > 0;
    const bool sources = force_field_[0].data() != nullptr || sponge_sig_.data() != nullptr ||
                         rot_.data() != nullptr || source || any_stress();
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
  //   2. the flow feels their buoyancy at the middle of the window, extrapolated from the
  //      values now and one window ago (now alone after set_scalar);
  //   3. the m flow steps (lattice scalars included); after each one the mass that
  //      its links carried through the faces is added up (link_flux.hpp);
  //   4. one Runge-Kutta step over the window of every finite-volume scalar, or several
  //      shorter ones where the bounds of a limited scheme or an eddy diffusivity need them
  //      (fv_parts()).
  // Not longer: from 0.65 on, round-off grows at a front that moves with the stream (Weno5, three
  // stages; at 0.8 to 3e-3 and at 1 to 0.3 of a step), far below the 1.43 of a single wave.
  static constexpr double kFvCfl = 0.5;
  static constexpr int kFvMaxWindow = 16;

  bool any_fv() const {
    for (const ScalarField& sc : scalars_)
      if (sc.fv) return true;
    return false;
  }
  // The value the buoyancy force reads.
  CView buoyant_value(int s) const { return scalars_[s].fv ? scalars_[s].c_mid : scalars_[s].c; }

  void no_populations(int s, const char* what) const {
    if (field(s, what).fv)
      throw std::invalid_argument(std::string("lattiflow::") + what + ": scalar " +
                                  std::to_string(s) + " uses " + fv_name(field(s, what).scheme) +
                                  " and has no populations (its value is scalar(s))");
  }
  // Scalar s, which must be a finite-volume one.
  const ScalarField& fv_field(int s, const char* what) const {
    const ScalarField& sc = field(s, what);
    if (!sc.fv)
      throw std::invalid_argument(std::string("lattiflow::") + what + ": scalar " +
                                  std::to_string(s) +
                                  " uses ScalarScheme::Lattice (its state is populations(s))");
    return sc;
  }
  ScalarField& fv_field(int s, const char* what) {
    return const_cast<ScalarField&>(std::as_const(*this).fv_field(s, what));
  }
  void no_fv_scalars(const char* what, const char* feature) const {
    if (any_fv())
      throw std::logic_error(std::string("lattiflow::") + what +
                             ": finite-volume scalars (ScalarScheme::Weno5, Muscl, ...) do not support " +
                             feature + " yet");
  }
  // The explicit update needs D m 4 dim <= 1 (RK3 is stable to 2.51 on the
  // negative real axis, RK2 to 2), and m >= 1.
  static void fv_check_diffusivity(double d, const char* what) {
    if (4.0 * S::dim * d > 1.0)
      throw std::invalid_argument(
          std::string("lattiflow::") + what + ": a finite-volume scalar needs diffusivity <= " +
          "1 / (4 dim) = " + std::to_string(0.25 / S::dim) + " (got " + std::to_string(d) +
          "); use ScalarScheme::Lattice for a diffusive scalar");
  }

  // What run() cannot do with finite-volume scalars (empty: all is supported).
  std::string fv_unsupported() {
    if (phase_on_) return "a phase field";
    if (!ibm_.empty()) return "immersed bodies (IBM)";
    if (pm_.active()) return "moving porous shapes";
    if (adj_.active() || sadj_.active() || shape_.active())
      return "the adjoint (set_brinkman, shape markers)";
    for (CellId id : ids_host_)
      if (id >= kFirstPorousId) return "porous zones (add_porous)";
    return "";
  }

  void advance_fv(int steps) {
    const std::string no = fv_unsupported();
    if (!no.empty())
      throw std::logic_error("lattiflow::run: finite-volume scalars (ScalarScheme::Weno5, Muscl, ...) do "
                             "not support " + no + " yet");
    for (const ScalarField& sc : scalars_)
      if (sc.fv && sc.relax) fv_check_sponge<S::dim>(sc.scheme, sponge_max_, sc.diffusivity);
    fv_parts_ = 1;
    // not known before the first window of the run, which has one step for a scalar with bounds
    if (steps > 0 && fv_nut_.data() != nullptr) fv_eddy_ = std::numeric_limits<double>::infinity();
    while (steps > 0) {
      const int m = std::min(steps, fv_start(fv_fixed_ > 0));
      for (int s = 0; s < int(scalars_.size()); ++s)
        if (scalars_[s].fv) fv_midpoint(s, scalars_[s].have_prev ? 0.5 * m / fv_m_prev_ : 0.0);
      if (fv_nut_.data() != nullptr) Kokkos::deep_copy(fv_nut_, Real(0));
      if (has_boundaries_) find_near();
      for (int k = 0; k < m; ++k) {
        flux_sum_ = k == 0 ? FluxSum::Start : FluxSum::Add;
        advance_flow(1);
        fv_add_links(k == 0);
      }
      fv_exchange();
      if (fv_nut_.data() != nullptr) fv_eddy_ = fv_largest_eddy() / m;
      bool limited = false;
      for (const ScalarField& sc : scalars_) limited |= fv_limited(sc.scheme) || sc.bounded();
      const double out = limited ? fv_outflow() : 0.0;
      for (int s = 0; s < int(scalars_.size()); ++s)
        if (scalars_[s].fv) fv_update(s, m, out);
      fv_m_prev_ = m;
      steps -= m;
    }
  }

 public:  // the steps below: CUDA lambdas need a public enclosing function
  using FvRange = Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>;

  // Step 1: the density into fv_rho_; returns the window m: the one of set_fv_window
  // (fixed), else the one that the flow allows. margin: a shorter one, to be kept while the flow
  // changes, with the largest |rho u_axis| of each axis wherever it occurs. An eddy diffusivity is known
  // after the window only, where fv_update() takes more parts if it has to; with margin, and for a
  // scalar with bounds, one part has to do: D and twice the largest one of the window before.
  int fv_start(bool fixed, bool margin = false) {
    // diffusion: D m 4 dim <= 1 (fv_check_diffusivity); a double, 1 / D can be too large for an int
    double most = fixed ? fv_fixed_ : kFvMaxWindow;
    const auto largest = [&](const ScalarField& sc) {
      const bool one_part = !fixed && (margin || sc.bounded()) && sc.prandtl > 0.0;
      return sc.diffusivity + (one_part ? 2.0 * fv_eddy_ / sc.prandtl : 0.0);
    };
    for (const ScalarField& sc : scalars_)
      if (sc.fv) most = std::min(most, 0.25 / (S::dim * largest(sc)));
    if (sponge_max_ > 0.0) most = std::min(most, 0.25 / sponge_max_);
    most = std::max(1.0, std::floor(most));
    if (fixed) {
      if (most < fv_fixed_)
        throw std::logic_error("lattiflow::run: the fixed window of " + std::to_string(fv_fixed_) +
                               " steps (set_fv_window) is too long for the diffusivity of a "
                               "finite-volume scalar or for the sponge layer: at most " +
                               std::to_string(int(most)) + " steps (1 / (4 dim D), 1 / (4 rate))");
      with_output_forcing([&](const auto& F) {
        compute_moments<S, Exec>(f_, flags_, table_, F, fv_rho_, VectorView(), state_viscosity_,
                                  bc_u_);
      });
      return fv_fixed_;
    }
    double cell = 0.0, mx[3] = {0.0, 0.0, 0.0};
    with_output_forcing([&](const auto& F) {
      density_and_flux<S, Exec>(f_, flags_, table_, F, fv_rho_, state_viscosity_, bc_u_, cell, mx);
    });
    const double flux = margin ? mx[0] + mx[1] + mx[2] : cell;
    int m = int(most);
    if (flux > 0.0) m = int(std::clamp(std::floor(kFvCfl / flux), 1.0, most));
    for (const ScalarField& sc : scalars_)
      if (sc.fv && (sc.scheme != ScalarScheme::Weno5 || sc.bounded())) {
        const double loss = fv_loss<S::dim>(flux, largest(sc), sc.relax ? sponge_max_ : 0.0);
        while (m > 1 && m * loss > 1.0) --m;
      }
    return m;
  }

  // Step 2: c_mid = c + r (c - c_prev), the value the buoyancy reads in the window.
  void fv_midpoint(int s, double r) {
    const CView c = scalars_[s].c, prev = scalars_[s].c_prev, mid = scalars_[s].c_mid;
    Kokkos::parallel_for(
        "lattiflow::fv_midpoint", fv_cells(), KOKKOS_LAMBDA(int x, int y, int z) {
          mid(x, y, z) = r == 0.0 ? c(x, y, z)
                                  : Real(c(x, y, z) + r * (double(c(x, y, z)) - prev(x, y, z)));
        });
  }

  // The cells beside a boundary cell, as a list, and the cell ids with these cells marked as
  // boundary cells. Only they need the rules for boundaries, in the time step and in
  // link_flux(), where these cost a GPU 14 times the short form.
  void find_near() {
    if (near_known_) return;
    if (!inner_ids_.data())
      inner_ids_ = FlagView("lattiflow::inner_ids", cfg_.nx, cfg_.ny, cfg_.nz);
    const FlagView flags = flags_, inner = inner_ids_;
    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    near_cells_ = list_cells<Exec, IndexList>(
        "lattiflow::near_cells", cells_, KOKKOS_LAMBDA(const index_t idx) {
          int x, y, z;
          cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
          const bool near = fv_near_boundary<S>([&](const int(&o)[3]) {
            return flags(wrap(x + o[0], nx), wrap(y + o[1], ny), wrap(z + o[2], nz));
          });
          inner(x, y, z) = near ? CellId(1) : flags(x, y, z);
          return near;
        });
    near_known_ = true;
  }

  // Step 3: add the mass that the links carried in the last flow step (f_next_ holds
  // the populations that were streamed) to fv_js_.
  void fv_add_links(bool first) {
    if (flux_sum_ != FluxSum::Off) fv_add_links<false>(first);  // the cells away from boundaries
    if (has_boundaries_) fv_add_links<true>(first);            // the cells beside them
    flux_sum_ = FluxSum::Off;
  }
  template <bool Near>
  void fv_add_links(bool first) {
    const FView f = f_next_, js = fv_js_;
    const FlagView flags = flags_;
    const TableView table = table_;
    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    const Real nu3 = Real(3.0 * viscosity());
    const FlagView inner = inner_ids_;
    const auto list = near_cells_;
    const bool skip = !Near && has_boundaries_;
    Kokkos::parallel_for(
        Near ? "lattiflow::fv_links_near" : "lattiflow::fv_links",
        FvRange(0, Near ? index_t(list.extent(0)) : cells_), KOKKOS_LAMBDA(const index_t k) {
          int x, y, z;
          cell_coords<Layout>(Near ? list(k) : k, nx, ny, nz, x, y, z);
          if (skip && is_boundary(inner(x, y, z))) return;
          const auto id = [&](const int(&o)[3]) {
            return flags(wrap(x + o[0], nx), wrap(y + o[1], ny), wrap(z + o[2], nz));
          };
          const auto pop = [&](const int(&o)[3], int i) {
            return f(wrap(x + o[0], nx), wrap(y + o[1], ny), wrap(z + o[2], nz), i);
          };
          for (int a = 0; a < S::dim; ++a) {
            const Real J = link_flux<S, Real, Near>(a, id, pop, table, nu3, Real(1));
            js(x, y, z, a) = first ? J : js(x, y, z, a) + J;
          }
        });
  }

  // After the window: density fv_rho1_ = rho_0 - div J - E, and E, the mass that
  // left through boundaries (0 away from them, round-off beside walls at rest).
  void fv_exchange() {
    const FView f = f_, js = fv_js_;
    const DensityView r0 = fv_rho_, r1 = fv_rho1_;
    const CView ex = fv_ex_;
    const FlagView flags = flags_;
    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    const bool walls = has_boundaries_;
    Kokkos::parallel_for(
        "lattiflow::fv_exchange", FvRange(0, cells_), KOKKOS_LAMBDA(const index_t idx) {
          int x, y, z;
          cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
          double r = r0(x, y, z);
          for (int a = 0; a < S::dim; ++a)
            r -= double(js(a == 0 ? wrap(x + 1, nx) : x, a == 1 ? wrap(y + 1, ny) : y,
                           a == 2 ? wrap(z + 1, nz) : z, a)) -
                 double(js(x, y, z, a));
          double out = 0;
          if (walls && !is_boundary(flags(x, y, z)) &&
              fv_near_boundary<S>([&](const int(&o)[3]) {
                return flags(wrap(x + o[0], nx), wrap(y + o[1], ny), wrap(z + o[2], nz));
              })) {
            double now = 0;
            for (int i = 0; i < S::Q; ++i) now += double(f(x, y, z, i));
            out = r - now;
            r = now;
          }
          ex(x, y, z) = Real(out);
          r1(x, y, z) = r;
        });
  }

  // The largest part of its mass that a cell gave away in the window (fv_parts()).
  double fv_outflow() const {
    const FView js = fv_js_;
    const DensityView r0 = fv_rho_, r1 = fv_rho1_;
    const CView ex = fv_ex_;
    const FlagView flags = flags_;
    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    double most = 0;
    Kokkos::parallel_reduce(
        "lattiflow::fv_outflow", FvRange(0, cells_),
        KOKKOS_LAMBDA(const index_t idx, double& acc) {
          int x, y, z;
          cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
          if (is_boundary(flags(x, y, z))) return;
          double out = Kokkos::fmax(double(ex(x, y, z)), 0.0);
          for (int a = 0; a < S::dim; ++a)
            out += Kokkos::fmax(double(js(a == 0 ? wrap(x + 1, nx) : x, a == 1 ? wrap(y + 1, ny) : y,
                                          a == 2 ? wrap(z + 1, nz) : z, a)), 0.0) -
                   Kokkos::fmin(double(js(x, y, z, a)), 0.0);
          acc = Kokkos::fmax(acc, out / Kokkos::fmin(double(r0(x, y, z)), double(r1(x, y, z))));
        },
        Kokkos::Max<double>(most));
    return most;
  }

  // The largest eddy viscosity of a cell, added up over the window.
  double fv_largest_eddy() const {
    const CView nut = fv_nut_;
    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    double most = 0;
    Kokkos::parallel_reduce(
        "lattiflow::fv_largest_eddy", FvRange(0, cells_),
        KOKKOS_LAMBDA(const index_t idx, double& acc) {
          int x, y, z;
          cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
          acc = Kokkos::fmax(acc, double(nut(x, y, z)));
        },
        Kokkos::Max<double>(most));
    return most;
  }

  // The cells whose step needs the rules for boundaries (weno_inner.hpp).
  void find_rule_cells() {
    if (fv_rules_known_) return;
    if (!fv_marks_.data())
      fv_marks_ = FlagView("lattiflow::fv_marks", cfg_.nx, cfg_.ny, cfg_.nz);
    fv_rule_list_ = fv_rule_cells<S, Exec, IndexList>(flags_, fv_marks_);
    fv_rules_known_ = true;
  }

  // Step 4: finite-volume scalar s over the window of m flow steps; out: fv_outflow().
  void fv_update(int s, int m, double out) {
    const ScalarField& sc = scalars_[s];
    const bool keeps = fv_limited(sc.scheme) || sc.bounded(), eddies = sc.prandtl > 0.0;
    const double D = sc.diffusivity + (eddies ? fv_eddy_ / sc.prandtl : 0.0);  // the largest
    const int n = keeps || eddies
                      ? fv_parts<S::dim>(keeps ? out : 0.0, D, sc.relax ? sponge_max_ : 0.0, m) : 1;
    fv_parts_ = std::max(fv_parts_, n);
    const auto update = [&](const auto& eddy) {
      if (sc.bounded() && n > 1)  // the flow sped up too much for one upwind step (scalar_bounds.hpp)
        fv_update(MusclFaces{ScalarScheme::Muscl}, eddy, s, m, n);
      else if (sc.scheme == ScalarScheme::Weno5)
        fv_update(WenoFaces{}, eddy, s, m, n);
      else
        fv_update(MusclFaces{sc.scheme}, eddy, s, m, n);
    };
    if (eddies)
      update(FvEddy<Real, CView>{fv_nut_});
    else
      update(FvNoEddy{});
  }
  template <class Faces, class Eddy>
  void fv_update(const Faces& faces, const Eddy& eddy, int s, int m, int n) {  // n: parts of the window
    ScalarField& sc = scalars_[s];
    ScalarStage<Faces, Real, CView, FView, DensityView, FlagView, TableView, FView, Eddy> st;
    st.faces = faces;
    st.eddy = eddy;
    if constexpr (Eddy::on) st.eddy.share = Real(1.0 / (n * sc.prandtl));
    st.js = fv_js_;
    st.r0 = fv_rho_;
    st.r1 = fv_rho1_;
    st.ex = fv_ex_;
    st.flags = flags_;
    st.table = table_;
    st.q = sc.q;
    st.bc_u = bc_u_;
    if (sc.relax) st.sig = sponge_sig_;
    st.tf = sc.target_field;
    st.target = Real(sc.target);
    st.n[0] = cfg_.nx;
    st.n[1] = cfg_.ny;
    st.n[2] = cfg_.nz;
    st.dim = S::dim;
    st.s = s;
    st.dt = Real(double(m) / n);
    st.D = Real(sc.diffusivity);
    st.rate = Real(sc.rate);
    for (int k = 0; k < 3; ++k) st.g[k] = Real(sc.g[k]);
    st.part.size = 1.0 / n;
    const bool bounded = sc.bounded() && !fv_limited(faces.scheme);
    if (bounded) st.anti = fv_anti_;
    const bool brief = fv_short_form<Exec>(st);  // weno_inner.hpp
    if (brief && has_boundaries_) find_rule_cells();
    const int stages = fv_stages(faces.scheme);
    CView from = sc.c;  // the values at the start of the window stay there: the next c_prev
    for (int i = 0; i < n; ++i) {
      const CView to = (n - i) % 2 == 1 ? sc.c_prev : fv_c1_;  // the last part ends in c_prev
      st.part.from = double(i) / n;
      st.c0 = from;
      for (int k = 0; k < stages; ++k) {  // the last but one into c2, the others into `to`
        st.c = k == 0 ? from : st.out;
        st.out = k == stages - 2 ? fv_c2_ : to;
        st.rk = fv_rk<Real>(k, stages);
        st.weight = Real(fv_weight(k, stages));
        if constexpr (!Eddy::on)
          if (brief) {
            run_short_form<S::dim, Exec>(Faces::label, st, has_boundaries_ ? fv_marks_ : FlagView(),
                                         has_boundaries_ ? fv_rule_list_ : IndexList());
            continue;
          }
        Kokkos::parallel_for(Faces::label, fv_cells(), st);
      }
      from = to;
    }
    for (int step = 0; bounded && step < 2; ++step)  // from: the new values, c_prev; the stages are free
      Kokkos::parallel_for("lattiflow::fv_bounds", fv_cells(),
                           FvBounds<Real, CView, FView, decltype(fv_rho1_), FlagView>{
                               from, fv_anti_, fv_rho1_, flags_, fv_c1_, fv_c2_, sc.lo, sc.hi,
                               {cfg_.nx, cfg_.ny, cfg_.nz}, S::dim, step == 1});
    std::swap(sc.c, sc.c_prev);
    sc.have_prev = true;
  }

  // sum rho C over the fluid cells: what the update of a finite-volume scalar keeps.
  double fv_total(const CView& c) const {
    const FView f = f_;
    const FlagView flags = flags_;
    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    double total = 0;
    Kokkos::parallel_reduce(
        "lattiflow::fv_total", FvRange(0, cells_),
        KOKKOS_LAMBDA(const index_t idx, double& acc) {
          int x, y, z;
          cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
          if (is_boundary(flags(x, y, z))) return;
          double r = 0;
          for (int i = 0; i < S::Q; ++i) r += double(f(x, y, z, i));
          acc += r * double(c(x, y, z));
        },
        total);
    return total;
  }

 private:
  Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>> fv_cells() const {
    return {{0, 0, 0}, {cfg_.nx, cfg_.ny, cfg_.nz}};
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
    pp.set_interface(p.sigma, p.width);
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
    if (sponge_sig_.data() != nullptr) no("sponge layers (set_sponge)");
    if (rot_.data() != nullptr)
      no("a rotation that differs from plane to plane (set_rotation_profile, a Stokes drift)");
    if (force_field_[0].data() != nullptr) no("a body force per cell (set_body_force_field)");
    if (!ibm_.empty()) no("immersed (IBM) bodies");
    if (pm_.active()) no("moving porous shapes");
    if (!link_qs_.empty()) no("interpolated bounce-back bodies (use WallMethod::Staircase)");
    if (cfg_.smagorinsky != 0.0) no("the Smagorinsky model");
    for (CellId c : ids_host_) {
      if (c >= kFirstPorousId) no("porous zones");
      if (is_boundary(c) && table_host_(c).type == kBcPressure) no("Pressure boundaries");
      if (is_boundary(c) && table_host_(c).type == kBcOutflow) no("Outflow boundaries");
      if (is_boundary(c) && *adjoint_unsupported_bc(table_host_(c))) no(adjoint_unsupported_bc(table_host_(c)));
    }
  }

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
                     const VectorView& u) const {
    compute_phase_outputs<S, Exec>(ph_phi_, ph_p_, ph_u_, flags_, table_, phase_params(), phi, rho,
                                   p, u);
    Kokkos::fence();
  }

  // The two-phase time loop (docs/algorithms/phase_step.md). One step:
  //   1. phi = sum_i h_i after streaming                PhaseSum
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
    Kokkos::Array<CView, kMaxScalars> stored;
    for (int s = 0; s < int(scalars_.size()); ++s) {
      h[s] = scalars_[s].h;
      stored[s] = stored_value(s);
    }
    with_output_forcing([&](const auto& F) {
      probe_cells<S, SS, Exec>(f_, h, int(scalars_.size()), flags_, table_, F,
                               state_viscosity_, cells, Kokkos::subview(out, sample, Kokkos::ALL, Kokkos::ALL),
                               stored, bc_u_);
    });
  }

  static std::vector<double> to_host(const ProbeView& out) {
    std::vector<double> res(out.size());
    Kokkos::deep_copy(Kokkos::View<double***, Kokkos::LayoutRight, Kokkos::HostSpace,
                                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                          res.data(), out.extent(0), out.extent(1), out.extent(2)),
                      out);
    return res;
  }

  // With a Brinkman field (set_brinkman) velocity() divides u by 1 - alpha/2
  // (adj_.fix_velocity); the probes v (samples x cells x values) get the same.
  std::vector<double> brinkman_probes(const std::vector<std::array<int, 3>>& cells,
                                      std::vector<double> v) const {
    if (!adj_.state_active() || cells.empty()) return v;
    const std::vector<double> a = adj_.state_brinkman(cfg_);
    const std::size_t nv = std::size_t(probe_values());
    for (std::size_t row = 0; row < v.size() / nv; ++row) {
      const auto& c = cells[row % cells.size()];
      const std::size_t k = (std::size_t(c[0]) * cfg_.ny + c[1]) * cfg_.nz + c[2];
      if ((!ids_host_.empty() && is_boundary(ids_host_[k])) || a[k] == 0.0) continue;
      const double s = 1.0 / (1.0 - 0.5 * a[k]);
      for (int d = 0; d < S::dim; ++d) v[row * nv + 1 + d] *= s;
    }
    return v;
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

  // The drag that the medium of porous zone `id` took from the fluid in the last step, and
  // its moment about `centre` (porous_force.hpp).
  std::array<double, 6> porous_force(CellId id, std::array<double, 3> centre) const {
    no_phase("boundary_force");
    std::array<double, 6> out{};
    Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> res(out.data(),
                                                                                          6);
    with_output_forcing([&](const auto& F) {
      using Fn = PorousDrag<S, FView, FlagView, TableView, std::decay_t<decltype(F)>>;
      Kokkos::parallel_reduce("lattiflow::porous_force",
                              Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, cells_),
                              Fn{6, f_, flags_, table_, F, state_viscosity_, id, cfg_.nx, cfg_.ny,
                                 cfg_.nz, {centre[0], centre[1], centre[2]}},
                              res);
    });
    Kokkos::fence();
    return out;
  }

  // ---- checkpoint: a pair of population buffers --------------------------------
  // C-order index of the boundary cells: the cells a time step does not rewrite.
  std::vector<index_t> boundary_cells() const {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), flags_);
    std::vector<index_t> out;
    for (int x = 0; x < cfg_.nx; ++x)
      for (int y = 0; y < cfg_.ny; ++y)
        for (int z = 0; z < cfg_.nz; ++z)
          if (is_boundary(h(x, y, z))) out.push_back((index_t(x) * cfg_.ny + y) * cfg_.nz + z);
    return out;
  }

  // `in` (read by the next step) in full; of `out` only the boundary cells
  // `bc`: the step writes every other cell of `out` before anything reads it.
  // Boundary cells keep their values, e.g. the ghost populations of an Outflow.
  void save_buffers(CheckpointWriter& w, const FView& in, const FView& out,
                    const std::vector<index_t>& bc) const {
    write_view(w, in);
    const int q = int(out.extent(3));
    std::vector<Real> v(bc.size() * q);
    if (!bc.empty()) {
      auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
      for (std::size_t k = 0; k < bc.size(); ++k) {
        const int z = bc[k] % cfg_.nz, y = bc[k] / cfg_.nz % cfg_.ny, x = bc[k] / cfg_.nz / cfg_.ny;
        for (int i = 0; i < q; ++i) v[k * q + i] = h(x, y, z, i);
      }
    }
    w.array(v.data(), v.size());
  }

  void load_buffers(CheckpointReader& r, const FView& in, const FView& out,
                    const std::vector<index_t>& bc, const std::string& what) {
    read_view(r, in, what);
    const int q = int(out.extent(3));
    std::vector<Real> v(bc.size() * q);
    r.array(v.data(), v.size(), what + " in boundary cells");
    Kokkos::deep_copy(out, in);
    if (bc.empty()) return;
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
    for (std::size_t k = 0; k < bc.size(); ++k) {
      const int z = bc[k] % cfg_.nz, y = bc[k] / cfg_.nz % cfg_.ny, x = bc[k] / cfg_.nz / cfg_.ny;
      for (int i = 0; i < q; ++i) h(x, y, z, i) = v[k * q + i];
    }
    Kokkos::deep_copy(out, h);
  }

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
  FView ib_mom_;  // (x, y, z, 4): rho and velocity without the IBM force
  bool has_springs_ = false;
  bool has_boundaries_ = false;
  double force_[3] = {0.0, 0.0, 0.0};
  CView force_field_[3];  // force per cell of the kernels, or empty: force_base_ and the formula
  CView force_base_[3];   // set_body_force_field, or empty
  std::vector<Formula> force_formula_;  // set_body_force_formula: one per component, or empty
  CView force_prev_[3];             // its values one step ago, when it reads the flow
  bool force_prev_known_ = false;
  long long flow_step_ = 0;  // time_step_, counted up within a run
  double gravity_[3] = {0.0, 0.0, 0.0};
  ForcingT state_forcing_;  // the force that goes with f_ (output_forcing)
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
  // Output buffers of device_density() / device_velocity() / device_scalar().
  ScalarView out_rho_;
  VectorView out_u_;
  ScalarView out_c_[kMaxScalars];
  long long time_step_ = 0;
  double last_seconds_ = 0.0;
  double last_mlups_ = 0.0;
};

}  // namespace lattiflow::detail
