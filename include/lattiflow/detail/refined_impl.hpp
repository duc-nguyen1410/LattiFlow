// Kokkos implementation of lattiflow::RefinedSolver (see lattiflow/refined.hpp).
// Internal header: only the lattiflow library compiles it. The algorithm is
// split into one file per step (docs/algorithms/refinement.md):
//
//   refined_blocks.hpp   blocks with a one-cell halo, reading upstream neighbours
//   refined_layout.hpp   block tree, 2:1 balance, halo / record / neighbour tables
//   refined_moments.hpp  moment records that cross a level interface
//   level_coupling.hpp   rebuild(), HaloFill: coarse <-> fine halo cells
//   refined_step.hpp     BlockStreamCollide: flow_cell() on every block cell
//   refined_output.hpp   density / velocity / scalar of a block cell
//   refined_force.hpp    force and torque on a bounce-back wall (momentum exchange)
//   refined_ibm.hpp      immersed (IBM) bodies on their level
//   refined_links.hpp    resting bodies with an interpolated wall (link fractions)
//
// The cell physics is the regular solver's flow_cell(), so both solvers
// compute exactly the same thing on a uniform grid; only the memory access
// differs (blocks instead of a periodic wrap).
//
// One level-0 time step, recursively for level L (time t -> t + dt_L), see
// step_level() = fill_halos() + stream_collide() + store_moments():
//   1. fill the halo cells of level L that face another level, at time t:
//        coarser neighbour : rebuilt from the coarse cell's moments,
//                            interpolated in time between t_c and t_c + dt_c
//                            (weight w = 0 for the first fine sub-step, 1/2
//                            for the second) and in space (linear)
//        finer neighbour   : rebuilt from the average of the 2^dim fine cells
//      (same-level neighbours are not copied: they are read in place)
//   2. stream + collide the interior of level L, swap the buffers
//   3. store the moments of the cells that feed another level
//   4. advance level L + 1 twice (w = 0, then w = 1/2)
// tau_L = 2^L (tau_0 - 1/2) + 1/2 keeps the viscosity uniform (acoustic
// scaling: same lattice velocity on every level); a body force scales as 2^-L.
// The full algorithm with formulas: docs/methods.md §14.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/detail/checkpoint.hpp"
#include "lattiflow/detail/level_coupling.hpp"
#include "lattiflow/detail/refined_blocks.hpp"
#include "lattiflow/detail/refined_force.hpp"
#include "lattiflow/detail/refined_layout.hpp"
#include "lattiflow/detail/refined_links.hpp"
#include "lattiflow/detail/refined_moments.hpp"
#include "lattiflow/detail/refined_output.hpp"
#include "lattiflow/detail/refined_step.hpp"
#include "lattiflow/detail/solver_impl.hpp"
#include "lattiflow/refined.hpp"

namespace lattiflow::detail {

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

template <class S, class Exec, class Real, int B>
class RefinedKokkosSolver final : public RefinedSolver {
  static_assert(std::is_same_v<Real, double> || std::is_same_v<Real, float>);

 public:
  static constexpr int D = S::dim;
  static constexpr int kB = B;      // interior cells per block edge
  static constexpr int kP = B + 2;  // padded edge
  using Shape = BlockShape<D, B>;
  using Mem = typename Exec::memory_space;
  using DeviceT = Kokkos::Device<Exec, Mem>;
  using FView = Kokkos::View<Real***, Kokkos::LayoutLeft, DeviceT>;
  using FlagView = Kokkos::View<CellId**, Kokkos::LayoutLeft, DeviceT>;
  using TableView = Kokkos::View<BcEntry<Real>*, DeviceT>;
  using HaloView = Kokkos::View<HaloEntry*, DeviceT>;
  using MView = Kokkos::View<Real**, Kokkos::LayoutLeft, DeviceT>;      // (record, moment)
  using CellList = Kokkos::View<int**, Kokkos::LayoutLeft, DeviceT>;    // (record, cell/block)
  using NbrView = Kokkos::View<int**, Kokkos::LayoutLeft, DeviceT>;     // (direction, block)
  using CView = Kokkos::View<Real**, Kokkos::LayoutLeft, DeviceT>;      // (cell, block)
  using SS = ScalarLattice<S>;
  using ScalarsT = BlockScalars<Real, FView, CView>;
  using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>;
  using Key = BlockKey;  // level, bx, by, bz
  using ValuesView = Kokkos::View<double***, Kokkos::LayoutRight, DeviceT>;  // (block, cell, comp)
  // Probe cells found in the block tree: per level, (output row, padded cell,
  // block) of the cells that level owns; probe series (sample, row, value).
  using WhereView = Kokkos::View<int* [3], Kokkos::LayoutRight, DeviceT>;
  using ProbeView = Kokkos::View<double***, Kokkos::LayoutRight, DeviceT>;

  RefinedKokkosSolver(const Config& cfg, Device resolved_device) : cfg_(cfg) {
    cfg_.device = resolved_device;
    cfg_.precision = std::is_same_v<Real, float> ? Precision::Single : Precision::Double;
    if (D == 2) cfg_.nz = 1;
    for (int n : {cfg_.nx, cfg_.ny, D == 3 ? cfg_.nz : kB})
      if (n < kB || n % kB != 0)
        throw std::invalid_argument("lattiflow: the refined solver needs a level-0 grid size that is a "
                                    "multiple of " + std::to_string(kB) + " in every direction");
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
    if (cfg_.collision == Collision::HRR)
      throw std::invalid_argument("lattiflow: the HRR collision is not available on RefinedSolver "
                                  "(not validated across level interfaces); use Solver, or BGK / "
                                  "TRT / MRT (+ LES) on refined grids");
    nb_ ={cfg_.nx / kB, cfg_.ny / kB, D == 3 ? cfg_.nz / kB : 1};
    table_ = TableView("lattiflow::boundaries", kMaxBoundaryIds);
    table_host_ = Kokkos::create_mirror_view(table_);
  }

  // ---- description -------------------------------------------------------
  const Config& config() const override { return cfg_; }
  int dim() const override { return D; }
  int block_size() const override { return B; }
  std::string backend() const override { return Exec::name(); }
  int num_levels() const override { return int(levels_.size()); }
  double tau(int level) const override {
    return std::ldexp(cfg_.tau - 0.5, level) + 0.5;
  }
  std::vector<BlockInfo> blocks() const override {
    std::vector<BlockInfo> out;
    for (int L = 0; L < num_levels(); ++L)
      for (const auto& c : levels_[L].coords) {
        const double size = std::ldexp(double(kB), -L);
        out.push_back({L, {c[0] * size, c[1] * size, c[2] * size}, size});
      }
    return out;
  }
  long long num_cells() const override {
    long long n = 0;
    for (const auto& l : levels_) n += 1LL * l.nblocks * Shape::interior;
    return n;
  }
  long long num_fluid_cells() const override {
    long long n = 0;
    for (const auto& l : levels_) n += l.fluid;
    return n;
  }
  std::size_t memory_bytes() const override {
    std::size_t blocks = 0;
    for (const auto& l : levels_) blocks += std::size_t(l.nblocks);
    return blocks * Shape::cells *
           (2 * S::Q * sizeof(Real) + 1 + scalars_.size() * (2 * SS::Q + 1) * sizeof(Real));
  }

  // ---- setup ---------------------------------------------------------------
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
    const bool profile = table_host_(id).profile;  // set_boundary_profile() stays
    table_host_(id) = make_bc_entry<Real>(b, D);
    table_host_(id).profile = profile && b.type == BoundaryType::Velocity;
    Kokkos::deep_copy(table_, table_host_);
  }

  void set_boundary_profile(CellId id, const VectorFn& u) override {
    if (!is_boundary(id) || id >= next_id_)
      throw std::invalid_argument("lattiflow::set_boundary_profile: id " + std::to_string(int(id)) +
                                  " was not returned by add_boundary()");
    if (!u) throw std::invalid_argument("lattiflow::set_boundary_profile: empty function");
    profiles_[id] = u;
    table_host_(id).profile = true;
    Kokkos::deep_copy(table_, table_host_);
    fill_profiles();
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

  void build(const GeometryFn& geometry, const Refinement& refinement) override {
    if (!levels_.empty())
      throw std::logic_error("lattiflow::RefinedSolver::build: the grid is already built (static)");
    for (const auto& r : refinement.boxes)
      if (r.level < 0 || r.level >= kMaxLevels)
        throw std::invalid_argument("lattiflow: refinement level must be 0.." +
                                    std::to_string(kMaxLevels - 1));
    for (const auto& r : refinement.near) {
      if (r.level < 0 || r.level >= kMaxLevels)
        throw std::invalid_argument("lattiflow: refinement level must be 0.." +
                                    std::to_string(kMaxLevels - 1));
      if (r.id == kFluid || r.id >= next_id_)
        throw std::invalid_argument("lattiflow: Refinement::near uses an unregistered boundary id");
    }
    geometry_ = geometry;
    // Refinement::near with an IBM body id refines around the body (its
    // cells are not marked: only make_leaves() sees it). The geometry is
    // evaluated with make_leaves()' margin around the cubes; IBM bodies mark
    // the cubes only (mark_near() has its own margin).
    const auto eval = [this, &refinement](int level, const std::vector<std::array<int, 3>>& corners,
                                          int extent, int margin) {
      std::vector<std::array<int, 3>> grown = corners;
      for (auto& c : grown)
        for (int d = 0; d < D; ++d) c[d] -= margin;
      const int e = extent + 2 * margin, ez = D == 3 ? e : 1;
      std::vector<CellId> ids = eval_geometry(level, grown, e);
      std::vector<CellId> ibm(ids.size(), kFluid);
      ibm_.mark_near(refinement, level, grown, e, ibm);
      const auto inside = [&](int c) { return c >= margin && c < margin + extent; };
      std::size_t k = 0;
      for (std::size_t b = 0; b < corners.size(); ++b)
        for (int cz = 0; cz < ez; ++cz)
          for (int cy = 0; cy < e; ++cy)
            for (int cx = 0; cx < e; ++cx, ++k)
              if (inside(cx) && inside(cy) && (D == 2 || inside(cz)) && ids[k] == kFluid)
                ids[k] = ibm[k];
      return ids;
    };
    const std::set<Key> leaves = make_leaves<D, B>(nb_, refinement, eval);
    create_levels(leaves);
    fill_profiles();
    {
      std::vector<std::vector<std::array<int, 3>>> coords;
      for (const auto& l : levels_) coords.push_back(l.coords);
      ibm_.built(coords, nb_);
    }
    set_uniform(1.0, 0.0, 0.0, 0.0);
    for (int s = 0; s < int(scalars_.size()); ++s) {  // scalars added before build()
      alloc_scalar(s);
      set_scalar_uniform(0.0, s);
    }
  }

  void set_uniform(double rho, double ux, double uy, double uz) override {
    require_built("set_uniform");
    if (D == 2) uz = 0.0;
    for (int L = 0; L < num_levels(); ++L) {
      Level& l = levels_[L];
      FView a = l.cur, b = l.old;
      const FlagView flags = l.flags;
      // The outputs read the stored f* as rho u = j* - F/2: store
      // f^eq(rho, u + F/(2 rho)) in fluid cells (as fields.hpp fill_uniform),
      // with the level's body force F (buoyancy and IBM forces not included).
      // Porous cells: j* = rho u (1 - a - b |u|) + eps F/2 (fields.hpp
      // add_half_force, with the level's viscosity and permeability).
      const double scale = std::ldexp(0.5, -L) / rho;
      const double hx = force_[0] * scale, hy = force_[1] * scale, hz = force_[2] * scale;
      const TableView table = table_;
      const double lev = std::ldexp(1.0, -L), nu = (tau(L) - 0.5) / 3.0;
      const double um = std::sqrt(ux * ux + uy * uy + uz * uz);
      Kokkos::parallel_for(
          "lattiflow::refined_fill", Policy(0, Shape::cells * l.nblocks),
          KOKKOS_LAMBDA(const index_t idx) {
            const int blk = idx / Shape::cells, p = idx - blk * Shape::cells;
            const CellId id = flags(p, blk);
            const bool fluid = !is_boundary(id) && id < kFirstPorousId;
            double vx = fluid ? ux + hx : ux, vy = fluid ? uy + hy : uy,
                   vz = fluid ? uz + hz : uz;
            if (id >= kFirstPorousId) {
              const auto e = table(id);
              const double eps = e.porosity;
              const double keep =
                  1.0 - 0.5 * eps * (nu * double(e.inv_k) * lev * lev + double(e.fe) * lev * um);
              vx = ux * keep + eps * hx;
              vy = uy * keep + eps * hy;
              vz = uz * keep + eps * hz;
            }
            LATTIFLOW_UNROLL
            for (int i = 0; i < S::Q; ++i) {
              const Real v = Real(feq<S, double>(i, rho, vx, vy, vz));
              a(p, i, blk) = v;
              b(p, i, blk) = v;
            }
          });
      // In a sponge layer the force of that collision includes the sponge
      // force of this u, -sig rho (u - ut) (fields.hpp add_half_force).
      if (sponge_on()) {
        const SrcT src = sources(L);
        Kokkos::parallel_for(
            "lattiflow::refined_fill_sponge", Policy(0, Shape::cells * l.nblocks),
            KOKKOS_LAMBDA(const index_t idx) {
              const int blk = idx / Shape::cells, p = idx - blk * Shape::cells;
              const CellId id = flags(p, blk);
              const double sig = src.sponge.template sigma<double>(p, blk, 0);
              if (is_boundary(id) || id >= kFirstPorousId || !(sig > 0.0)) return;
              double ut[3];
              src.sponge.target(p, blk, 0, ut);
              const double vx = ux + hx - 0.5 * sig * (ux - ut[0]);
              const double vy = uy + hy - 0.5 * sig * (uy - ut[1]);
              const double vz = uz + hz - 0.5 * sig * (uz - ut[2]);
              LATTIFLOW_UNROLL
              for (int i = 0; i < S::Q; ++i) {
                const Real v = Real(feq<S, double>(i, rho, vx, vy, vz));
                a(p, i, blk) = v;
                b(p, i, blk) = v;
              }
            });
      }
    }
    state_force_ = buoyancy();
    sync_sponge_state();
    init_moments();
    time_step_ = 0;
  }

  void set_body_force(double fx, double fy, double fz) override {
    force_ = {fx, fy, D == 3 ? fz : 0.0};
  }

  // ---- immersed bodies (refined_ibm.hpp) ------------------------------------
  CellId add_geometry(const Mesh& mesh, const GeometryOptions& o) override {
    if (D != 3)
      throw std::invalid_argument("lattiflow::RefinedSolver::add_geometry: a Mesh needs a 3D "
                                  "lattice (use a Polygon in 2D)");
    if (mesh.triangles.empty()) throw std::invalid_argument("lattiflow: empty mesh");
    if (is_wall_body(o)) return add_wall_body(mesh, o);
    double vol = 0;  // enclosed volume (divergence theorem)
    for (const auto& t : mesh.triangles) {
      const auto &a = mesh.vertices.at(t[0]), &b = mesh.vertices.at(t[1]), &c = mesh.vertices.at(t[2]);
      vol += a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) +
             a[2] * (b[0] * c[1] - b[1] * c[0]);
    }
    const double s = o.placement.scale;
    return add_ibm(
        [mesh, pl = o.placement](double f) {
          Placement p = pl;
          p.scale *= f;
          for (double& v : p.offset) v *= f;
          return make_markers(mesh, p, kIbmSpacing, kIbmRetraction);
        },
        std::abs(vol) / 6 * s * s * s, o);
  }

  CellId add_geometry(const Polygon& poly, const GeometryOptions& o) override {
    if (D != 2)
      throw std::invalid_argument("lattiflow::RefinedSolver::add_geometry: a Polygon needs a 2D "
                                  "lattice (use a Mesh in 3D)");
    const std::size_t n = poly.points.size();
    if (n < 3) throw std::invalid_argument("lattiflow: a polygon needs at least 3 points");
    if (is_wall_body(o)) return add_wall_body(poly, o);
    double area = 0;
    for (std::size_t k = 0; k < n; ++k)
      area += poly.points[k][0] * poly.points[(k + 1) % n][1] -
              poly.points[k][1] * poly.points[(k + 1) % n][0];
    const double s = o.placement.scale;
    return add_ibm(
        [poly, pl = o.placement](double f) {
          Placement p = pl;
          p.scale *= f;
          for (double& v : p.offset) v *= f;
          return make_markers(poly, p, kIbmSpacing, kIbmRetraction);
        },
        std::abs(area) / 2 * s * s, o);
  }

  // An IBM body: the force sums of its level (refined_ibm.hpp). A boundary id
  // of the geometry: momentum exchange over its links on every level
  // (refined_force.hpp), from the populations at the end of the last level-0
  // step. A level-L link carries 2^(-dim L) of the mass of a level-0 link,
  // 2^L times per level-0 step: factor 2^(-(dim - 1) L) to level-0 units.
  std::array<double, 6> boundary_force(CellId id, std::array<double, 3> centre) const override {
    if (ibm_.has(id)) return ibm_.force(id, centre);
    if (!is_boundary(id) || id >= next_id_)
      throw std::invalid_argument("lattiflow::RefinedSolver::boundary_force: id " +
                                  std::to_string(int(id)) +
                                  " is neither a boundary registered with add_boundary() nor a "
                                  "body added with add_geometry()");
    require_built("boundary_force");
    std::array<double, 6> out{};
    for (int L = 0; L < num_levels(); ++L) {
      const Level& l = levels_[L];
      if (l.nblocks == 0) continue;
      WhereView coords("lattiflow::block_coords", l.nblocks);
      Kokkos::deep_copy(coords,
                        Kokkos::View<const int* [3], Kokkos::LayoutRight, Kokkos::HostSpace,
                                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>(l.coords[0].data(),
                                                                              l.nblocks));
      BlockMomentumExchange<S, Real, FView, FlagView, TableView, WhereView, NbrView, B> fn{
          6, l.cur, l.flags, table_, coords, id, std::ldexp(1.0, -L),
          {centre[0], centre[1], centre[2]}, l.nbr, l.links};
      std::array<double, 6> sum{};
      Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> res(
          sum.data(), 6);
      Kokkos::parallel_reduce("lattiflow::refined_momentum_exchange",
                              Policy(0, Shape::interior * l.nblocks), fn, res);
      Kokkos::fence();
      const double scale = std::ldexp(1.0, -(D - 1) * L);
      for (int k = 0; k < 6; ++k) out[k] += scale * sum[k];
    }
    return out;
  }
  void set_body_motion(CellId id, std::array<double, 3> velocity,
                       std::array<double, 3> angular_velocity) override {
    ibm_.set_motion(id, velocity, angular_velocity);
  }
  std::array<double, 3> body_position(CellId id) const override { return ibm_.position(id); }
  std::array<double, 3> body_displacement(CellId id) const override {
    return ibm_.displacement(id);
  }
  std::array<double, 3> body_velocity(CellId id) const override { return ibm_.velocity(id); }
  int body_level(CellId id) const override { return ibm_.level(id); }

  // ---- scalars and buoyancy ----------------------------------------------------
  int add_scalar(double diffusivity) override {
    if (!(diffusivity > 0.0))
      throw std::invalid_argument("lattiflow::add_scalar: diffusivity must be > 0");
    if (int(scalars_.size()) >= kMaxScalars)
      throw std::runtime_error("lattiflow::add_scalar: at most " + std::to_string(kMaxScalars) +
                               " scalars are supported");
    scalars_.push_back({diffusivity});
    const int s = int(scalars_.size()) - 1;
    if (!levels_.empty()) {
      alloc_scalar(s);
      set_scalar_uniform(0.0, s);
    }
    return s;
  }

  int num_scalars() const override { return int(scalars_.size()); }
  double scalar_diffusivity(int s) const override {
    return info(s, "scalar_diffusivity").diffusivity;
  }

  void set_scalar_uniform(double value, int s) override {
    info(s, "set_scalar_uniform");
    require_built("set_scalar_uniform");
    for (int L = 0; L < num_levels(); ++L) fill_scalar(L, s, CView(), value);
    init_scalar_moments(s);
  }

  void set_scalar(const ScalarFn& fn, int s) override {
    info(s, "set_scalar");
    require_built("set_scalar");
    if (!fn) throw std::invalid_argument("lattiflow::set_scalar: empty function");
    // Values at every padded cell (halo positions wrapped into the domain).
    std::vector<std::vector<double>> vals(num_levels());
    for (int L = 0; L < num_levels(); ++L) {
      const Level& l = levels_[L];
      const auto n = grid(L);
      const double h = std::ldexp(1.0, -L);
      const std::size_t total = std::size_t(Shape::cells) * l.nblocks;
      std::vector<double> x(total), y(total), z(total, 0.0);
      for (int b = 0; b < l.nblocks; ++b)
        for (int p = 0; p < Shape::cells; ++p) {
          const int c[3] = {p % kP - 1, (p / kP) % kP - 1, D == 3 ? p / (kP * kP) - 1 : 0};
          double* out[3] = {&x[std::size_t(b) * Shape::cells + p],
                            &y[std::size_t(b) * Shape::cells + p],
                            &z[std::size_t(b) * Shape::cells + p]};
          for (int d = 0; d < D; ++d) {
            const int g = (l.coords[b][d] * kB + c[d] + n[d]) % n[d];
            *out[d] = (g + 0.5) * h;
          }
        }
      vals[L].resize(total);
      fn(total, x.data(), y.data(), z.data(), vals[L].data());
    }
    for (int L = 0; L < num_levels(); ++L) {
      const Level& l = levels_[L];
      Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::HostSpace,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>
          hv(vals[L].data(), Shape::cells, l.nblocks);
      CView dv("lattiflow::scalar_init", Shape::cells, l.nblocks);
      auto mirror = Kokkos::create_mirror_view(dv);
      for (int b = 0; b < l.nblocks; ++b)
        for (int p = 0; p < Shape::cells; ++p) mirror(p, b) = Real(hv(p, b));
      Kokkos::deep_copy(dv, mirror);
      fill_scalar(L, s, dv, 0.0);
    }
    init_scalar_moments(s);
  }

  std::vector<double> scalar(int M, int s) const override {
    info(s, "scalar");
    return sample(M, 2 + s);
  }

  double total_scalar(int s) const override {
    info(s, "total_scalar");
    require_built("total_scalar");
    double total = 0;
    for (int L = 0; L < num_levels(); ++L) {
      const Level& l = levels_[L];
      const FView h = l.sc[s].h;
      const FlagView f = l.flags;
      const bool stored = source_on(s);  // sum_i h_i = C + Q/2 there: the value kept per cell
      const CView c = l.sc[s].c;
      double m = 0;
      Kokkos::parallel_reduce(
          "lattiflow::refined_total_scalar", Policy(0, Shape::interior * l.nblocks),
          KOKKOS_LAMBDA(const index_t idx, double& acc) {
            const int b = idx / Shape::interior;
            int x, y, z;
            Shape::coords(idx - b * Shape::interior, x, y, z);
            const int p = Shape::index(x, y, z);
            if (is_boundary(f(p, b))) return;
            if (stored) {
              acc += double(c(p, b));
              return;
            }
            for (int i = 0; i < SS::Q; ++i) acc += double(h(p, i, b));
          },
          m);
      total += std::ldexp(m, -D * L);
    }
    return total;
  }

  void set_gravity(double gx, double gy, double gz) override {
    gravity_ = {gx, gy, D == 3 ? gz : 0.0};
  }

  void set_buoyancy(int s, double expansion, double reference) override {
    info(s, "set_buoyancy");
    scalars_[s].expansion = expansion;
    scalars_[s].reference = reference;
  }

  // ---- scalar source terms and sponge layers ----------------------------------
  // As Solver::set_scalar_source / set_sponge (solver_impl.hpp), per level:
  // the fields are evaluated at the cell centres of every level, the rates
  // stored times 2^-L.
  void set_scalar_source(int s, const RefinedScalarSource& src) override {
    info(s, "set_scalar_source");
    require_built("set_scalar_source");
    std::vector<std::vector<double>> q;
    if (src.field) q = eval_cells(src.field);
    const bool any = any_nonzero(q);
    std::vector<SrcT> before;
    for (int L = 0; L < num_levels(); ++L) before.push_back(sources(L));
    scalars_[s].rate = src.rate;
    for (int a = 0; a < 3; ++a) scalars_[s].g[a] = a < D ? src.velocity[a] : 0.0;
    for (int L = 0; L < num_levels(); ++L)
      levels_[L].sc[s].q =
          any ? to_cells(L, q[L], std::ldexp(1.0, -L), "lattiflow::refined_source") : CView();
    for (int L = 0; L < num_levels(); ++L) shift_source(L, s, before[L], sources(L));
    Kokkos::fence();
  }

  void set_sponge(const RefinedSponge& sp) override {
    require_built("set_sponge");
    const int ns = int(scalars_.size());
    std::vector<std::vector<double>> rate;
    if (sp.rate) rate = eval_cells(sp.rate);
    for (const auto& l : rate)
      for (double r : l)
        if (!(r >= 0.0 && r < 2.0))
          throw std::invalid_argument(
              "lattiflow::set_sponge: the rate must be >= 0 and below 2 per level-0 time step (got " +
              std::to_string(r) + "). A difference to the target shrinks by (1 - rate/2) / (1 + "
              "rate/2) per step: at rate 2 it is gone in one step and the velocity of the cell "
              "can no longer be read from its populations. Use rates well below 1.");
    if (int(sp.scalars.size()) > ns || int(sp.scalar_fields.size()) > ns)
      throw std::invalid_argument("lattiflow::set_sponge: got scalar targets for " +
                                  std::to_string(std::max(sp.scalars.size(), sp.scalar_fields.size())) +
                                  " scalars, but the solver has " + std::to_string(ns) +
                                  " (call add_scalar() first)");
    const bool any = any_nonzero(rate);
    std::vector<std::vector<double>> ut;  // the target velocity profile: 3 values per cell
    if (any && sp.velocity_field) {
      ut.resize(num_levels());
      for (int L = 0; L < num_levels(); ++L) {
        std::vector<double> x, y, z;
        cell_centres(L, x, y, z);
        ut[L].assign(3 * x.size(), 0.0);
        sp.velocity_field(x.size(), x.data(), y.data(), z.data(), ut[L].data());
      }
    }
    std::vector<std::vector<std::vector<double>>> tf(ns);  // the scalars' target profiles
    for (std::size_t k = 0; any && k < sp.scalar_fields.size(); ++k)
      if (sp.scalar_fields[k]) tf[k] = eval_cells(sp.scalar_fields[k]);
    std::vector<SrcT> before;
    for (int L = 0; L < num_levels(); ++L) before.push_back(sources(L));
    for (int L = 0; L < num_levels(); ++L) {
      Level& l = levels_[L];
      l.sponge.sig =
          any ? to_cells(L, rate[L], std::ldexp(1.0, -L), "lattiflow::refined_sponge_rate") : CView();
      for (int a = 0; a < 3; ++a) {
        l.sponge.utf[a] = CView();
        if (ut.empty()) continue;  // the third component of a 2D profile is zero
        l.sponge.utf[a] = a < D ? to_cells(L, ut[L], 1.0, "lattiflow::refined_sponge_u", a, 3)
                                : CView("lattiflow::refined_sponge_u", Shape::cells, l.nblocks);
      }
    }
    for (int a = 0; a < 3; ++a) sponge_u_[a] = a < D ? sp.velocity[a] : 0.0;
    for (int s = 0; s < ns; ++s) {
      const std::size_t k = std::size_t(s);
      ScalarInfo& sc = scalars_[s];
      sc.relax = false;
      sc.target = 0.0;
      for (Level& l : levels_) l.sc[s].tf = CView();
      if (!any) continue;
      if (!tf[k].empty()) {
        sc.relax = true;
        for (int L = 0; L < num_levels(); ++L)
          levels_[L].sc[s].tf = to_cells(L, tf[k][L], 1.0, "lattiflow::refined_sponge_c");
      } else if (k < sp.scalars.size() && !std::isnan(sp.scalars[k])) {
        sc.relax = true;
        sc.target = sp.scalars[k];
      }
    }
    for (int L = 0; L < num_levels(); ++L) {
      const SrcT after = sources(L);
      for (int s = 0; s < ns; ++s) shift_source(L, s, before[L], after);
    }
    Kokkos::fence();
  }

  // ---- time stepping -----------------------------------------------------
  void run(int steps) override {
    require_built("run");
    if (steps < 0) throw std::invalid_argument("lattiflow::run: steps must be >= 0");
    Kokkos::fence();
    const FlushDenormals flush;
    const SteadyTimer timer;
    advance(steps);
    Kokkos::fence();
    finish_run(steps, timer.seconds());
  }

  long long time_step() const override { return time_step_; }

  // ---- checkpoint and restart (checkpoint.hpp, docs/algorithms/checkpoint.md) --
  // Arrays in the order of the views (the same on every device).
  void save_checkpoint(const std::string& path) const override {
    require_built("save_checkpoint");
    Kokkos::fence();
    CheckpointWriter w(path);
    checkpoint_header(w, "refined", lattice_name(D, S::Q), cfg_.nx, cfg_.ny, cfg_.nz,
                      precision_name(sizeof(Real)), 1);
    w.header("block size", B);
    w.header("levels", static_cast<long long>(levels_.size()));
    for (std::size_t L = 0; L < levels_.size(); ++L)
      w.header("blocks of level " + std::to_string(L), levels_[L].nblocks);
    w.header("scalars", static_cast<long long>(scalars_.size()));
    w.header("immersed bodies", ibm_.num_bodies());
    w.value(std::int64_t(time_step_));
    w.value(state_force_);  // the force of the last step
    for (const Level& l : levels_) {
      w.array(l.coords.data(), l.coords.size());
      write_view(w, l.cur, false);
      write_view(w, l.old, false);
      write_view(w, l.mom_old, false);
      write_view(w, l.mom_new, false);
      for (const auto& sc : l.sc) {
        write_view(w, sc.h, false);
        write_view(w, sc.h_old, false);
        write_view(w, sc.c, false);
      }
    }
    ibm_.save(w);
    w.close();
  }

  void load_checkpoint(const std::string& path) override {
    require_built("load_checkpoint");
    CheckpointReader r(path);
    check_header(r, "refined", lattice_name(D, S::Q), cfg_.nx, cfg_.ny, cfg_.nz,
                 precision_name(sizeof(Real)), 1);
    r.expect("block size", B);
    r.expect("levels", static_cast<long long>(levels_.size()));
    for (std::size_t L = 0; L < levels_.size(); ++L)
      r.expect("blocks of level " + std::to_string(L), levels_[L].nblocks);
    r.expect("scalars", static_cast<long long>(scalars_.size()));
    r.expect("immersed bodies", ibm_.num_bodies());
    time_step_ = r.value<std::int64_t>();
    state_force_ = r.value<Buoyancy<Real>>();
    for (std::size_t L = 0; L < levels_.size(); ++L) {
      Level& l = levels_[L];
      std::vector<std::array<int, 3>> coords(l.coords.size());
      r.array(coords.data(), coords.size(), "blocks of level " + std::to_string(L));
      if (coords != l.coords)
        r.fail("the blocks of level " + std::to_string(L) +
               " are not at the same places in the file and in this solver. Build the solver "
               "with the same refinement as the run that wrote the file, then load it");
      read_view(r, l.cur, "populations", false);
      read_view(r, l.old, "populations", false);
      read_view(r, l.mom_old, "level coupling", false);
      read_view(r, l.mom_new, "level coupling", false);
      for (auto& sc : l.sc) {
        read_view(r, sc.h, "scalar populations", false);
        read_view(r, sc.h_old, "scalar populations", false);
        read_view(r, sc.c, "scalar values", false);
      }
    }
    ibm_.load(r);
    sync_sponge_state();  // not in the file: the sponge set now (as Solver)
    Kokkos::fence();
  }

  // ---- zero-copy views and probes ------------------------------------------
  DeviceArray device_populations(int level, int field) override {
    const Level& l = levels_[built_level(level, "device_populations")];
    if (field >= 0) info(field, "device_populations");
    const FView& v = field < 0 ? l.cur : l.sc[field].h;
    // v(padded cell, i, block) -> (block, x, y[, z], i), halo included
    DeviceArray a = array_at(v.data(), int(sizeof(Real) * 8));
    a.shape = {std::int64_t(l.nblocks)};
    a.strides = {std::int64_t(v.stride(2))};
    for (int d = 0, s = 1; d < D; ++d, s *= Shape::p) {
      a.shape.push_back(Shape::p);
      a.strides.push_back(s);
    }
    a.shape.push_back(std::int64_t(v.extent(1)));
    a.strides.push_back(std::int64_t(v.stride(1)));
    return a;
  }
  DeviceArray device_density(int level) override { return device_values(level, 0, "device_density"); }
  DeviceArray device_velocity(int level) override {
    return device_values(level, 1, "device_velocity");
  }
  DeviceArray device_scalar(int level, int s) override {
    info(s, "device_scalar");
    return device_values(level, 2 + s, "device_scalar");
  }

  std::vector<double> probe(const std::vector<std::array<int, 3>>& cells,
                            int level) const override {
    const auto where = locate(cells, level, "probe");
    ProbeView out("lattiflow::probes", 1, cells.size(), probe_values());
    record_probes(where, out, 0);
    return to_host(out);
  }

  std::vector<double> run_probes(int steps, const std::vector<std::array<int, 3>>& cells,
                                 int level, int every) override {
    require_built("run_probes");
    if (steps < 0) throw std::invalid_argument("lattiflow::run_probes: steps must be >= 0");
    if (every < 1) throw std::invalid_argument("lattiflow::run_probes: every must be >= 1");
    const auto where = locate(cells, level, "run_probes");
    const int samples = steps / every;
    ProbeView out("lattiflow::probe_series", samples, cells.size(), probe_values());
    Kokkos::fence();
    const SteadyTimer timer;
    for (int k = 0; k < samples; ++k) {
      advance(every);
      record_probes(where, out, k);
    }
    advance(steps - samples * every);
    Kokkos::fence();
    finish_run(steps, timer.seconds());
    return to_host(out);
  }

  // ---- results -------------------------------------------------------------
  std::vector<double> density(int level) const override { return sample(level, 0); }
  std::vector<double> velocity(int level) const override { return sample(level, 1); }

  std::vector<int> level_map(int level) const override {
    require_built("level_map");
    const auto n = grid(level);
    std::vector<int> out(std::size_t(n[0]) * n[1] * n[2], -1);
    for (int L = 0; L < num_levels(); ++L)
      for_each_sample(L, level, [&](int, int, std::size_t o, double) { out[o] = L; });
    return out;
  }

  double total_mass() const override {
    require_built("total_mass");
    double total = 0;
    for (int L = 0; L < num_levels(); ++L) {
      const Level& l = levels_[L];
      const FView g = l.cur;
      const FlagView f = l.flags;
      double m = 0;
      Kokkos::parallel_reduce(
          "lattiflow::refined_mass", Policy(0, Shape::interior * l.nblocks),
          KOKKOS_LAMBDA(const index_t idx, double& acc) {
            const int b = idx / Shape::interior;
            int x, y, z;
            Shape::coords(idx - b * Shape::interior, x, y, z);
            const int p = Shape::index(x, y, z);
            if (is_boundary(f(p, b))) return;
            double c = 0.0;
            for (int i = 0; i < S::Q; ++i) c += double(g(p, i, b));
            acc += c;
          },
          m);
      total += std::ldexp(m, -D * L);
    }
    return total;
  }

  double last_run_seconds() const override { return last_seconds_; }
  double last_mlups() const override { return last_mlups_; }

 private:
  struct Level {
    int nblocks = 0;
    std::vector<std::array<int, 3>> coords;  // block coordinates at this level
    FView cur, old;                          // populations at t and (after a step) t - dt
    FlagView flags;
    HaloView halo;  // halo cells fed by another level (same-level ones are read in place)
    NbrView nbr;    // same-level neighbour block per direction (3^dim), or -1
    // Cells whose moments feed the halo of another level, and their moments
    // at the previous and the current time of this level.
    CellList mom_cells;
    MView mom_old, mom_new;
    CellList stencil;  // (record, kStencil): interpolation neighbours, see HaloFill
    long long fluid = 0;  // fluid interior cells
    Real omega = 1;
    BlockLinks<DeviceT> links;  // wall fractions of interpolated bounce-back, or empty
    FView bc_u;  // (padded cell, a, block): inlet profile velocities, or empty
    struct Scalar {
      FView h, h_old;  // populations h_i (cell, i, block), like cur / old
      CView c;         // C per cell, written every step (buoyancy, output)
      CView q;         // per-cell source of this level (times 2^-L), or empty
      CView tf;        // per-cell sponge target, or empty
    };
    std::vector<Scalar> sc;
    // Sponge layer (set_sponge): rate of this level per padded cell (the
    // level-0 rate times 2^-L; empty: none) and the target velocity profile
    // (or empty: uniform). state: the sponge that goes with the stored
    // populations (the one of the last step), for the outputs.
    struct SpongeFields {
      CView sig, utf[3];
    };
    SpongeFields sponge, sponge_state;
  };

  struct ScalarInfo {
    double diffusivity = 0.0;
    double expansion = 0.0, reference = 0.0;
    // Source term (set_scalar_source) and sponge target (set_sponge), level-0 values.
    double rate = 0.0, g[3] = {0.0, 0.0, 0.0};
    bool relax = false;   // relaxed by the sponge
    double target = 0.0;  // towards this value (or the level's profile tf)
  };

  // ---- scalar source terms and sponge layers (helpers) -------------------------
  using SrcT = BlockSources<Real, CView>;
  bool sponge_on() const { return !levels_.empty() && levels_[0].sponge.sig.data() != nullptr; }
  // Scalar s has a source term or is relaxed by the sponge: its populations
  // hold sum_i h_i = C + Q/2, its value is Level::Scalar::c.
  bool source_on(int s) const {
    const ScalarInfo& sc = scalars_[s];
    return sc.rate != 0.0 || sc.g[0] != 0.0 || sc.g[1] != 0.0 || sc.g[2] != 0.0 ||
           (!levels_.empty() && s < int(levels_[0].sc.size()) &&  // not yet during build()
            levels_[0].sc[s].q.data() != nullptr) ||
           (sponge_on() && sc.relax);
  }
  bool sources_on() const {
    if (sponge_on()) return true;
    for (int s = 0; s < int(scalars_.size()); ++s)
      if (source_on(s)) return true;
    return false;
  }

  // The sponge and the scalar sources of level L as the kernels see them: the
  // rates times 2^-L. `output`: with the sponge that goes with the stored
  // populations (sponge_state) instead of the one set now.
  SrcT sources(int L, bool output = false) const {
    SrcT t;
    const Level& l = levels_[L];
    const double scale = std::ldexp(1.0, -L);
    const auto& sp = output ? l.sponge_state : l.sponge;
    t.sponge.sponge = sp.sig.data() != nullptr;
    t.sponge.sig = {sp.sig};
    for (int a = 0; a < 3; ++a) {
      t.sponge.ut[a] = Real(output ? sponge_u_state_[a] : sponge_u_[a]);
      t.sponge.utf[a] = {sp.utf[a]};
    }
    for (int s = 0; s < int(l.sc.size()); ++s) {
      const ScalarInfo& sc = scalars_[s];
      t.scalar.on[s] = source_on(s);
      t.scalar.rate[s] = Real(sc.rate * scale);
      for (int a = 0; a < 3; ++a) t.scalar.g[s][a] = Real(sc.g[a] * scale);
      t.scalar.q[s] = {l.sc[s].q};
      t.scalar.relax[s] = sponge_on() && sc.relax;
      t.scalar.target[s] = Real(sc.target);
      t.scalar.tf[s] = {l.sc[s].tf};
    }
    t.scalar.sig = {l.sponge.sig};
    return t;
  }

  // The sponge of the stored populations is the one set now (after a reset,
  // a step or load_checkpoint).
  void sync_sponge_state() {
    for (Level& l : levels_) l.sponge_state = l.sponge;
    for (int a = 0; a < 3; ++a) sponge_u_state_[a] = sponge_u_[a];
  }

  // Positions (level-0 units) of every padded cell of level L, halo positions
  // wrapped into the domain: x, y, z of cell p of block b at b * Shape::cells + p.
  void cell_centres(int L, std::vector<double>& x, std::vector<double>& y,
                    std::vector<double>& z) const {
    const Level& l = levels_[L];
    const auto n = grid(L);
    const double h = std::ldexp(1.0, -L);
    const std::size_t total = std::size_t(Shape::cells) * l.nblocks;
    x.assign(total, 0.0);
    y.assign(total, 0.0);
    z.assign(total, 0.0);
    for (int b = 0; b < l.nblocks; ++b)
      for (int p = 0; p < Shape::cells; ++p) {
        const int c[3] = {p % kP - 1, (p / kP) % kP - 1, D == 3 ? p / (kP * kP) - 1 : 0};
        double* out[3] = {&x[std::size_t(b) * Shape::cells + p], &y[std::size_t(b) * Shape::cells + p],
                          &z[std::size_t(b) * Shape::cells + p]};
        for (int d = 0; d < D; ++d)
          *out[d] = ((l.coords[b][d] * kB + c[d] + n[d]) % n[d] + 0.5) * h;
      }
  }
  // fn at the cell centres of every level: [L][b * Shape::cells + p].
  std::vector<std::vector<double>> eval_cells(const ScalarFn& fn) const {
    std::vector<std::vector<double>> v(num_levels());
    for (int L = 0; L < num_levels(); ++L) {
      std::vector<double> x, y, z;
      cell_centres(L, x, y, z);
      v[L].resize(x.size());
      fn(x.size(), x.data(), y.data(), z.data(), v[L].data());
    }
    return v;
  }
  // Host values (see eval_cells; every `stride`-th from `first`), times
  // `scale`, as a per-cell field of level L.
  CView to_cells(int L, const std::vector<double>& v, double scale, const char* label,
                 int first = 0, int stride = 1) const {
    const Level& l = levels_[L];
    CView dv(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), Shape::cells,
             l.nblocks);
    auto mirror = Kokkos::create_mirror_view(dv);
    for (int b = 0; b < l.nblocks; ++b)
      for (int p = 0; p < Shape::cells; ++p)
        mirror(p, b) = Real(v[(std::size_t(b) * Shape::cells + p) * stride + first] * scale);
    Kokkos::deep_copy(dv, mirror);
    return dv;
  }
  static bool any_nonzero(const std::vector<std::vector<double>>& v) {
    for (const auto& l : v)
      for (double a : l)
        if (a != 0.0) return true;
    return false;
  }

  const ScalarInfo& info(int s, const char* what) const {
    if (scalars_.empty())
      throw std::logic_error(std::string("lattiflow::") + what + ": call add_scalar(diffusivity) first");
    if (s < 0 || s >= int(scalars_.size()))
      throw std::out_of_range(std::string("lattiflow::") + what + ": scalar index " +
                              std::to_string(s) + " out of range (have " +
                              std::to_string(scalars_.size()) + ")");
    return scalars_[s];
  }

  // Scalar relaxation time on a level (same scaling as the flow: tau - 1/2
  // doubles per level).
  double tau_s(int s, int level) const {
    return std::ldexp(scalars_[s].diffusivity / SS::cs2, level) + 0.5;
  }

  // Level-0 force model: body force + buoyancy.
  Buoyancy<Real> buoyancy() const {
    Buoyancy<Real> m;
    double f0[3] = {force_[0], force_[1], force_[2]};
    const bool g = gravity_[0] != 0.0 || gravity_[1] != 0.0 || gravity_[2] != 0.0;
    for (int s = 0; s < int(scalars_.size()); ++s) {
      if (!g || scalars_[s].expansion == 0.0) continue;
      m.n = s + 1;
      for (int a = 0; a < 3; ++a) {
        const double b = -gravity_[a] * scalars_[s].expansion;  // F += b (C - C0)
        m.b[s][a] = Real(b);
        f0[a] -= b * scalars_[s].reference;
      }
    }
    for (int a = 0; a < 3; ++a) m.f0[a] = Real(f0[a]);
    return m;
  }

  // The scalars of level L as the kernels see them; `current` selects the
  // populations at the current time (h) as input, else the previous (h_old).
  // `output`: with the force that goes with the stored populations
  // (state_force_) instead of the force set now.
  ScalarsT scalars_for(int L, bool current, bool output = false) const {
    ScalarsT t;
    const Level& l = levels_[L];
    t.n = int(l.sc.size());
    t.buoy = output ? state_force_ : buoyancy();
    t.n_buoyant = t.buoy.n;
    const Real scale = Real(std::ldexp(1.0, -L));
    for (int a = 0; a < 3; ++a) {
      t.buoy.f0[a] *= scale;
      for (int s = 0; s < kMaxScalars; ++s) t.buoy.b[s][a] *= scale;
    }
    for (int s = 0; s < t.n; ++s) {
      t.h_in[s] = current ? l.sc[s].h : l.sc[s].h_old;
      t.h_out[s] = l.sc[s].h_old;
      t.c[s] = l.sc[s].c;
      t.omega[s] = Real(1.0 / tau_s(s, L));
    }
    return t;
  }

  void alloc_scalar(int s) {
    for (auto& l : levels_) {
      if (int(l.sc.size()) > s) continue;
      const auto alloc = [&](const char* label) {
        return FView(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)),
                     Shape::cells, SS::Q, l.nblocks);
      };
      l.sc.push_back({alloc("lattiflow::refined_h"), alloc("lattiflow::refined_h_old"),
                      CView("lattiflow::refined_c", Shape::cells, l.nblocks)});
    }
  }

  // Interface moments of every level at the current time (after a reset).
  void init_moments() {
    for (int L = 0; L < num_levels(); ++L) {
      store_moments(L, levels_[L].cur, scalars_for(L, true));
      Kokkos::deep_copy(levels_[L].mom_old, levels_[L].mom_new);
    }
    Kokkos::fence();
  }

  // Interface moments of scalar s alone, old and new, after set_scalar. The
  // records of the flow and of the other scalars stay those of the last step:
  // init_moments() would derive them again from the stored populations, which
  // gives the moments one step ahead and changes the flow at the interfaces.
  void init_scalar_moments(int s) {
    for (int L = 0; L < num_levels(); ++L) {
      Level& l = levels_[L];
      if (l.mom_cells.extent(0) == 0) continue;
      const MView both[2] = {l.mom_new, l.mom_old};  // a plain array: nvcc rejects a braced list here
      for (const MView& out : both) {
        if (sources_on())
          store_moments(L, l.cur, scalars_for(L, true), out, s, sources(L));
        else
          store_moments(L, l.cur, scalars_for(L, true), out, s, NoBlockSources{});
      }
    }
    Kokkos::fence();
  }

  void require_built(const char* what) const {
    if (levels_.empty())
      throw std::logic_error(std::string("lattiflow::RefinedSolver::") + what +
                             ": call build() first");
  }

  // Number of cells per direction of the uniform grid of `level`.
  std::array<int, 3> grid(int level) const {
    if (level < 0 || level >= kMaxLevels)
      throw std::invalid_argument("lattiflow: level must be 0.." + std::to_string(kMaxLevels - 1));
    return {cfg_.nx << level, cfg_.ny << level, D == 3 ? cfg_.nz << level : 1};
  }

  int built_level(int level, const char* what) const {
    require_built(what);
    if (level < 0 || level >= num_levels())
      throw std::out_of_range(std::string("lattiflow::") + what + ": level " +
                              std::to_string(level) + " out of range (have " +
                              std::to_string(num_levels()) + ")");
    return level;
  }

  // ---- zero-copy views and probes (helpers) ------------------------------------
  DeviceArray array_at(void* data, int bits) const {
    DeviceArray a;
    a.data = data;
    a.bits = bits;
    a.gpu = !Kokkos::SpaceAccessibility<Kokkos::HostSpace, Mem>::accessible;
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr (std::is_same_v<Exec, Kokkos::Cuda>) a.device_id = Exec().cuda_device();
#endif
    return a;
  }

  // density / velocity / scalar of level L's interior cells into the buffer
  // out_[(what, L)] = d(block, interior cell, component), shown as
  // (block, x, y[, z]) or (dim, block, x, y[, z]) through strides.
  DeviceArray device_values(int level, int what, const char* name) {
    const int L = built_level(level, name);
    ValuesView& d = out_[{what, L}];
    if (!d.data()) d = ValuesView("lattiflow::refined_out", levels_[L].nblocks, Shape::interior, 3);
    values_on_device(L, what, d);
    Kokkos::fence();
    DeviceArray a = array_at(d.data(), 64);
    if (what == 1) {  // component axis first
      a.shape.push_back(D);
      a.strides.push_back(1);
    }
    a.shape.push_back(levels_[L].nblocks);
    a.strides.push_back(3 * Shape::interior);
    for (int k = 0, s = 3; k < D; ++k, s *= kB) {
      a.shape.push_back(kB);
      a.strides.push_back(s);
    }
    return a;
  }

  // The leaf cell containing the centre of each cell of the uniform grid of
  // `level`: one list per level, see WhereView.
  std::vector<WhereView> locate(const std::vector<std::array<int, 3>>& cells, int level,
                                const char* what) const {
    require_built(what);
    const auto n = grid(level);
    std::vector<std::vector<std::array<int, 3>>> found(num_levels());
    std::vector<std::map<std::array<int, 3>, int>> index(num_levels());
    for (int L = 0; L < num_levels(); ++L)
      for (int b = 0; b < levels_[L].nblocks; ++b) index[L][levels_[L].coords[b]] = b;
    for (std::size_t k = 0; k < cells.size(); ++k) {
      const auto& c = cells[k];
      for (int d = 0; d < 3; ++d)
        if (c[d] < 0 || c[d] >= n[d])
          throw std::out_of_range(std::string("lattiflow::") + what + ": cell (" +
                                  std::to_string(c[0]) + ", " + std::to_string(c[1]) + ", " +
                                  std::to_string(c[2]) + ") is outside the level-" +
                                  std::to_string(level) + " grid");
      bool hit = false;
      for (int L = 0; L < num_levels() && !hit; ++L) {
        std::array<int, 3> g{0, 0, 0}, blk{0, 0, 0}, x{0, 0, 0};
        for (int d = 0; d < D; ++d) {  // the level-L cell holding the centre of cell c
          g[d] = L <= level ? c[d] >> (level - L) : (c[d] << (L - level)) + (1 << (L - level - 1));
          blk[d] = g[d] / kB;
          x[d] = g[d] - blk[d] * kB;
        }
        const auto it = index[L].find(blk);
        if (it == index[L].end()) continue;
        found[L].push_back({int(k), Shape::index(x[0], x[1], x[2]), it->second});
        hit = true;
      }
    }
    std::vector<WhereView> out(num_levels());
    for (int L = 0; L < num_levels(); ++L) {
      out[L] = WhereView("lattiflow::probe_cells", found[L].size());
      Kokkos::View<const int* [3], Kokkos::LayoutRight, Kokkos::HostSpace,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>
          h(found[L].empty() ? nullptr : found[L][0].data(), found[L].size());
      Kokkos::deep_copy(out[L], h);
    }
    return out;
  }

  static std::vector<double> to_host(const ProbeView& out) {
    std::vector<double> res(out.size());
    Kokkos::deep_copy(Kokkos::View<double***, Kokkos::LayoutRight, Kokkos::HostSpace,
                                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                          res.data(), out.extent(0), out.extent(1), out.extent(2)),
                      out);
    return res;
  }

  // ---- layout ----------------------------------------------------------------
  // Evaluate the geometry at the centres of cubes of `extent` cells (at
  // `level`) whose lower corners are `corners` (cell coordinates at `level`).
  std::vector<CellId> eval_geometry(int level, const std::vector<std::array<int, 3>>& corners,
                                    int extent) const {
    const int ez = D == 3 ? extent : 1;
    const std::size_t per = std::size_t(extent) * extent * ez, n = per * corners.size();
    std::vector<CellId> ids(n, kFluid);
    if (n == 0) return ids;
    if (!geometry_) {
      mark_wall_bodies(level, corners, extent, ids);
      return ids;
    }
    std::vector<double> x(n), y(n), z(n, 0.0);
    const double h = std::ldexp(1.0, -level);
    const std::array<int, 3> g = grid(level);
    const auto wrapped = [](int i, int n) { return (i % n + n) % n; };  // cubes may reach past the ends
    std::size_t k = 0;
    for (const auto& c : corners)
      for (int cz = 0; cz < ez; ++cz)
        for (int cy = 0; cy < extent; ++cy)
          for (int cx = 0; cx < extent; ++cx, ++k) {
            x[k] = (wrapped(c[0] + cx, g[0]) + 0.5) * h;
            y[k] = (wrapped(c[1] + cy, g[1]) + 0.5) * h;
            if (D == 3) z[k] = (wrapped(c[2] + cz, g[2]) + 0.5) * h;
          }
    geometry_(n, x.data(), y.data(), z.data(), ids.data());
    for (CellId id : ids)
      if ((is_boundary(id) && id >= next_id_) || (id >= kFirstPorousId && id >= next_porous_))
        throw std::invalid_argument("lattiflow: the geometry returned id " + std::to_string(int(id)) +
                                    ", which was not registered with add_boundary()");
    mark_wall_bodies(level, corners, extent, ids);
    return ids;
  }

  // ---- resting bodies with an interpolated wall (refined_links.hpp) ----------
  // As Solver: a body at rest with WallMethod::Auto or Interpolated is a wall
  // with interpolated bounce-back; everything else goes to the IBM.
  static bool is_wall_body(const GeometryOptions& o) {
    bool moving = o.spring.mass > 0;
    for (int a = 0; a < 3; ++a)
      moving = moving || o.velocity[a] != 0.0 || o.angular_velocity[a] != 0.0;
    if (o.method == WallMethod::Interpolated && moving)
      throw std::invalid_argument("lattiflow::add_geometry: a moving body needs WallMethod::IBM "
                                  "(or Auto)");
    return o.method == WallMethod::Interpolated || (o.method == WallMethod::Auto && !moving);
  }

  template <class Body>
  CellId add_wall_body(const Body& body, const GeometryOptions& o) {
    if (!levels_.empty())
      throw std::invalid_argument(
          "lattiflow::RefinedSolver::add_geometry: a body at rest with an interpolated wall "
          "(WallMethod::Interpolated, or Auto without a motion) must be added before build(): "
          "the refinement is static and build() marks the cells of the body. After build() "
          "only immersed boundary bodies (WallMethod::IBM) can be added");
    const CellId id = add_boundary({BoundaryType::Wall});
    wall_bodies_.push_back(make_wall_body(id, body, o.placement));
    return id;
  }

  static Directions directions() {
    Directions d;
    d.q = S::Q;
    for (int i = 0; i < S::Q; ++i) d.c.push_back({S::cx(i), S::cy(i), S::cz(i)});
    return d;
  }

  // Body w at `level`, rasterised when first needed.
  const WallRaster& wall_raster(int w, int level) const {
    auto it = wall_rasters_.find({w, level});
    if (it == wall_rasters_.end())
      it = wall_rasters_
               .emplace(std::pair<int, int>{w, level},
                        rasterize_body(wall_bodies_[w], level, grid(level), D, directions()))
               .first;
    return it->second;
  }

  // Mark the cells inside the bodies with their ids, where the geometry gives
  // fluid or a porous zone (arguments as eval_geometry). A body is rasterised
  // at a level only if a cube reaches into its window there.
  void mark_wall_bodies(int level, const std::vector<std::array<int, 3>>& corners, int extent,
                        std::vector<CellId>& ids) const {
    const int ez = D == 3 ? extent : 1;
    const std::array<int, 3> g = grid(level);
    const auto wrapped = [](int i, int n) { return (i % n + n) % n; };
    for (int w = 0; w < int(wall_bodies_.size()); ++w) {
      std::array<int, 3> lo, n;
      body_window(wall_bodies_[w], level, g, D, lo, n);
      if (n[0] <= 0 || n[1] <= 0 || n[2] <= 0) continue;
      const auto reaches = [&](int c, int a) {  // cells c .. c + extent - 1 (periodic) meet the window
        for (int i = 0; i < (a < D ? extent : 1); ++i) {
          const int v = wrapped(c + i, g[a]);
          if (v >= lo[a] && v < lo[a] + n[a]) return true;
        }
        return false;
      };
      const WallRaster* r = nullptr;
      std::size_t k = 0;
      for (const auto& c : corners) {
        if (!(reaches(c[0], 0) && reaches(c[1], 1) && reaches(c[2], 2))) {
          k += std::size_t(extent) * extent * ez;
          continue;
        }
        if (r == nullptr) r = &wall_raster(w, level);
        for (int cz = 0; cz < ez; ++cz)
          for (int cy = 0; cy < extent; ++cy)
            for (int cx = 0; cx < extent; ++cx, ++k)
              if ((ids[k] == kFluid || ids[k] >= kFirstPorousId) &&
                  r->has(wrapped(c[0] + cx, g[0]), wrapped(c[1] + cy, g[1]),
                         D == 3 ? wrapped(c[2] + cz, g[2]) : 0))
                ids[k] = wall_bodies_[w].id;
      }
    }
  }

  // The link fractions of every level from the block tables, on the device.
  void make_wall_links(const std::vector<LevelTables>& t) {
    if (wall_bodies_.empty()) return;
    std::vector<long long> cells(wall_bodies_.size(), 0);
    for (int L = 0; L < int(t.size()); ++L) {
      Level& l = levels_[L];
      std::vector<const WallRaster*> rasters(wall_bodies_.size(), nullptr);
      for (int w = 0; w < int(wall_bodies_.size()); ++w)
        if (auto it = wall_rasters_.find({w, L}); it != wall_rasters_.end()) rasters[w] = &it->second;
      const LinkTable lt = make_block_links<D, B>(L, t[L], wall_bodies_, rasters, directions());
      for (int b = 0; b < l.nblocks; ++b)
        for (int r = 0; r < Shape::interior; ++r) {
          int x, y, z;
          Shape::coords(r, x, y, z);
          const CellId id = t[L].flags[std::size_t(b) * Shape::cells + Shape::index(x, y, z)];
          for (std::size_t w = 0; w < wall_bodies_.size(); ++w)
            if (id == wall_bodies_[w].id) ++cells[w];
        }
      if (lt.row.empty()) continue;
      const int rows = int(lt.q.size() / S::Q);
      l.links.row = decltype(l.links.row)("lattiflow::refined_link_row", Shape::cells, l.nblocks);
      Kokkos::deep_copy(l.links.row,
                        Kokkos::View<const int**, Kokkos::LayoutLeft, Kokkos::HostSpace,
                                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                            lt.row.data(), Shape::cells, l.nblocks));
      l.links.q = decltype(l.links.q)("lattiflow::refined_link_q", rows, S::Q);
      Kokkos::deep_copy(l.links.q,
                        Kokkos::View<const float**, Kokkos::LayoutRight, Kokkos::HostSpace,
                                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>(lt.q.data(), rows,
                                                                              S::Q));
    }
    for (std::size_t w = 0; w < wall_bodies_.size(); ++w)
      if (cells[w] == 0)
        throw std::invalid_argument(
            "lattiflow::add_geometry: body " + std::to_string(int(wall_bodies_[w].id)) +
            " covers no cell centre (check its placement and size)");
    wall_rasters_.clear();  // the windows are not needed after build()
  }
  auto geometry_eval() const {
    return [this](int level, const std::vector<std::array<int, 3>>& corners, int extent) {
      return eval_geometry(level, corners, extent);
    };
  }

  // Blocks per level, the memory check, then the tables (refined_layout.hpp)
  // copied to the device.
  void create_levels(const std::set<Key>& leaves) {
    std::vector<LevelTables> t = block_lists(leaves);
    const int nlev = int(t.size());
    levels_.assign(nlev, Level{});
    for (int L = 0; L < nlev; ++L) {
      levels_[L].nblocks = t[L].nblocks;
      levels_[L].coords = t[L].coords;
    }

    std::size_t need = memory_bytes(), avail = free_device_bytes<Exec>();
    if (need > avail)
      throw std::runtime_error("lattiflow: the refined grid needs " +
                               std::to_string(need / 1073741824.0) + " GiB but only " +
                               std::to_string(avail / 1073741824.0) + " GiB is free on " +
                               Exec::name());

    make_tables<D, B>(nb_, t, geometry_eval());
    make_wall_links(t);

    has_boundaries_ = false;
    for (int L = 0; L < nlev; ++L) {
      Level& l = levels_[L];
      LevelTables& tl = t[L];
      l.fluid = tl.fluid;
      for (CellId id : tl.flags) has_boundaries_ = has_boundaries_ || id != kFluid;
      const auto alloc = [&](const char* label) {
        return FView(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)),
                     Shape::cells, S::Q, l.nblocks);
      };
      try {
        l.cur = alloc("lattiflow::refined_g");
        l.old = alloc("lattiflow::refined_g_old");
      } catch (const std::exception& e) {
        throw std::runtime_error(std::string("lattiflow: could not allocate the refined grid: ") +
                                 e.what());
      }
      l.flags = FlagView("lattiflow::refined_ids", Shape::cells, l.nblocks);
      Kokkos::View<CellId**, Kokkos::LayoutLeft, Kokkos::HostSpace,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>
          hf(tl.flags.data(), Shape::cells, l.nblocks);
      Kokkos::deep_copy(l.flags, hf);
      l.nbr = NbrView("lattiflow::neighbours", 27, l.nblocks);
      Kokkos::View<int**, Kokkos::LayoutLeft, Kokkos::HostSpace,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>
          hn(tl.nbrs.data(), 27, l.nblocks);
      Kokkos::deep_copy(l.nbr, hn);
      l.halo = HaloView("lattiflow::halo", tl.halo.size());
      Kokkos::View<HaloEntry*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hh(
          tl.halo.data(), tl.halo.size());
      Kokkos::deep_copy(l.halo, hh);
      const int nm = int(tl.mom_cells.size() / 2);
      l.mom_cells = CellList("lattiflow::moment_cells", nm, 2);
      auto hc = Kokkos::create_mirror_view(l.mom_cells);
      for (int k = 0; k < nm; ++k) {
        hc(k, 0) = tl.mom_cells[2 * k];
        hc(k, 1) = tl.mom_cells[2 * k + 1];
      }
      Kokkos::deep_copy(l.mom_cells, hc);
      l.stencil = CellList("lattiflow::stencils", nm, kStencil);  // zero = no neighbour data
      auto hs = Kokkos::create_mirror_view(l.stencil);
      for (const auto& [rec, s] : tl.stencils)
        for (int j = 0; j < kStencil; ++j) hs(rec, j) = s[j];
      Kokkos::deep_copy(l.stencil, hs);
      l.mom_old = MView("lattiflow::moments_old", nm, kRecord<D>);
      l.mom_new = MView("lattiflow::moments_new", nm, kRecord<D>);
      l.omega = Real(1.0 / tau(L));
    }
  }

  // Inlet profile velocities (set_boundary_profile) of every level, at the
  // cells whose id has a profile, halo cells included: the function at the
  // cell centres in level-0 units (periodic images wrapped into the domain).
  void fill_profiles() {
    if (profiles_.empty() || levels_.empty()) return;
    for (int L = 0; L < num_levels(); ++L) {
      Level& l = levels_[L];
      if (l.bc_u.data() == nullptr)
        l.bc_u = FView("lattiflow::refined_bc_profile", Shape::cells, 3, l.nblocks);
      auto h = Kokkos::create_mirror_view(l.bc_u);
      Kokkos::deep_copy(h, l.bc_u);
      const auto ids = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), l.flags);
      const int n[3] = {cfg_.nx << L, cfg_.ny << L, D == 3 ? cfg_.nz << L : 1};
      const double hL = std::ldexp(1.0, -L);
      for (const auto& [id, fn] : profiles_) {
        std::vector<double> x, y, z;
        std::vector<std::array<int, 2>> at;  // (padded cell, block)
        for (int b = 0; b < l.nblocks; ++b)
          for (int p = 0; p < Shape::cells; ++p) {
            if (ids(p, b) != id) continue;
            const int c[3] = {p % kP - 1, (p / kP) % kP - 1, D == 3 ? p / (kP * kP) - 1 : 0};
            double r[3] = {0.0, 0.0, 0.0};
            for (int d = 0; d < D; ++d)
              r[d] = (((l.coords[b][d] * B + c[d]) % n[d] + n[d]) % n[d] + 0.5) * hL;
            x.push_back(r[0]);
            y.push_back(r[1]);
            z.push_back(r[2]);
            at.push_back({p, b});
          }
        std::vector<double> u(3 * at.size(), 0.0);
        if (!at.empty()) fn(at.size(), x.data(), y.data(), z.data(), u.data());
        for (std::size_t k = 0; k < at.size(); ++k)
          for (int a = 0; a < 3; ++a) h(at[k][0], a, at[k][1]) = Real(u[3 * k + a]);
      }
      Kokkos::deep_copy(l.bc_u, h);
    }
  }

  // Moments of level L's interface cells, pulled from `g` and the scalars'
  // h_in (post-collision at the previous time) into mom_new; the previous
  // mom_new becomes mom_old.
  void store_moments(int L, const FView& g, const ScalarsT& sc) {
    Level& l = levels_[L];
    std::swap(l.mom_old, l.mom_new);
    if (l.mom_cells.extent(0) == 0) return;
    if (sources_on())
      store_moments(L, g, sc, l.mom_new, -1, sources(L));
    else
      store_moments(L, g, sc, l.mom_new, -1, NoBlockSources{});
  }
  // The records into `out`; only >= 0: those of this scalar alone. src: the
  // level's sponge and scalar sources, or NoBlockSources.
  template <class Src>
  void store_moments(int L, const FView& g, const ScalarsT& sc, const MView& out, int only,
                     const Src& src) {
    Level& l = levels_[L];
    StoreMoments<S, Real, FView, FlagView, TableView, MView, CellList, NbrView, ScalarsT, B, Src> st{
        g, l.flags, table_, l.mom_cells, out, l.nbr, sc};
    st.omega = l.omega;
    st.lev = Real(std::ldexp(1.0, -L));
    st.bc_u = l.bc_u;
    st.only = only;
    st.src = src;
    st.links = l.links;
    Kokkos::parallel_for(only < 0 ? "lattiflow::store_moments" : "lattiflow::store_scalar_moments",
                         Kokkos::RangePolicy<Exec>(0, l.mom_cells.extent(0)), st);
  }

  // ---- time stepping -----------------------------------------------------
  // run() without the fences and the bookkeeping of finish_run().
  // The default BGK without LES runs the plain collide() (BgkOnly).
  void advance(int steps) {
    if (sponge_on() && ibm_.num_bodies() > 0)
      throw std::logic_error("lattiflow::run: sponge layers (set_sponge) cannot be combined with "
                             "immersed (IBM) bodies yet");
    if (steps > 0) state_force_ = buoyancy();  // the force of the last step, for the outputs
    if (steps > 0) sync_sponge_state();
    const bool general = has_boundaries_ || force_[0] != 0.0 || force_[1] != 0.0 ||
                         force_[2] != 0.0 || ibm_.active() || sources_on();
    if (cfg_.collision == Collision::BGK && cfg_.smagorinsky == 0.0)
      advance(steps, general, BgkOnly{});
    else
      advance(steps, general,
              CollisionModel<Real>{cfg_.collision, Real(cfg_.trt_lambda),
                                   Real(cfg_.smagorinsky * cfg_.smagorinsky)});
  }

  void finish_run(int steps, double seconds) {
    last_seconds_ = seconds;
    double updates = 0;
    for (int L = 0; L < num_levels(); ++L) updates += std::ldexp(double(levels_[L].fluid), L);
    last_mlups_ = (steps > 0 && last_seconds_ > 0) ? updates * steps / last_seconds_ / 1e6 : 0.0;
    time_step_ += steps;
  }

  template <class Model>
  void advance(int steps, bool general, const Model& model) {
    for (int s = 0; s < steps; ++s) {
      if (ibm_.active()) ibm_.begin_step();
      if (!scalars_.empty())
        step_level<true, true>(0, Real(0), model);
      else if (general)
        step_level<true, false>(0, Real(0), model);
      else
        step_level<false, false>(0, Real(0), model);
    }
  }

  // One step of level L (t -> t + dt_L), then two steps of level L + 1. Each
  // sub-step is its own function so that extra physics plugs in at one place
  // (docs/algorithms/refined_step.md, "Where extra physics goes").
  template <bool General, bool Scalars, class Model>
  void step_level(int L, Real w, const Model& model) {
    Level& l = levels_[L];
    fill_halos(L, w, model);
    if (ibm_.on(L)) ibm_forcing(L);
    stream_collide<General, Scalars>(L, model);
    std::swap(l.cur, l.old);
    for (auto& s : l.sc) std::swap(s.h, s.h_old);
    if (ibm_.on(L)) ibm_.move(L);
    store_moments(L, l.old, scalars_for(L, false));
    if (L + 1 < num_levels()) {
      step_level<General, Scalars>(L + 1, Real(0), model);
      step_level<General, Scalars>(L + 1, Real(0.5), model);
    }
  }

  // Halo cells of level L that face another level, at time t (w: weight of
  // the coarse level's new moments). Same-level neighbours are read in place.
  template <class Model>
  void fill_halos(int L, Real w, const Model& model) {
    if (sources_on())
      fill_halos(L, w, model, sources(L));
    else
      fill_halos(L, w, model, NoBlockSources{});
  }
  // src: the level's sponge and scalar sources, or NoBlockSources.
  template <class Model, class Src>
  void fill_halos(int L, Real w, const Model& model, const Src& src) {
    Level& l = levels_[L];
    const bool coarser = L > 0, finer = L + 1 < num_levels();
    using Fill = HaloFill<S, Real, FView, MView, HaloView, CellList, Model, Src>;
    if (l.halo.extent(0) > 0) {
      Fill fill;
      fill.src = src;
      fill.entries = l.halo;
      fill.dst = l.cur;
      if (coarser) {
        fill.coarse_old = levels_[L - 1].mom_old;
        fill.coarse_new = levels_[L - 1].mom_new;
        fill.stencil = levels_[L - 1].stencil;
      }
      fill.own = l.mom_new;
      if (finer) fill.fine = levels_[L + 1].mom_new;
      fill.w = w;
      fill.omega = l.omega;
      fill.scale_c = Real(coarser ? tau(L) / (2.0 * tau(L - 1)) : 1.0);
      fill.scale_f = Real(finer ? 2.0 * tau(L) / tau(L + 1) : 1.0);
      if constexpr (Fill::kGeneral) {  // TRT / MRT / LES
        fill.model = model;
        fill.tau_l = Real(tau(L));
        fill.tau_lc = Real(coarser ? tau(L - 1) : 1.0);
        fill.tau_lf = Real(finer ? tau(L + 1) : 1.0);
      }
      fill.lev = Real(std::ldexp(1.0, -L));
      fill.lev_c = Real(std::ldexp(1.0, -(L - 1)));
      fill.lev_f = Real(std::ldexp(1.0, -(L + 1)));
      fill.buoy = buoyancy();
      fill.nsc = int(l.sc.size());
      for (int s = 0; s < fill.nsc; ++s) {
        fill.hdst[s] = l.sc[s].h;
        fill.omega_s[s] = Real(1.0 / tau_s(s, L));
        fill.scale_sc[s] = Real(coarser ? tau_s(s, L) / (2.0 * tau_s(s, L - 1)) : 1.0);
        fill.scale_sf[s] = Real(finer ? 2.0 * tau_s(s, L) / tau_s(s, L + 1) : 1.0);
      }
      Kokkos::parallel_for("lattiflow::halo_fill", Kokkos::RangePolicy<Exec>(0, l.halo.extent(0)),
                           fill);
    }
  }

  // Stream + collide the interior cells of level L: l.cur -> l.old.
  template <bool General, bool Scalars, class Model>
  void stream_collide(int L, const Model& model) {
    if constexpr (General) {  // a sponge or scalar sources: their own kernels
      if (sources_on()) {
        stream_collide<General, Scalars>(L, model, sources(L));
        return;
      }
    }
    stream_collide<General, Scalars>(L, model, NoBlockSources{});
  }
  template <bool General, bool Scalars, class Model, class Src>
  void stream_collide(int L, const Model& model, const Src& src) {
    Level& l = levels_[L];
    const Real scale = Real(std::ldexp(1.0, -L));  // force in level lattice units
    BlockStreamCollide<S, Real, FView, FlagView, TableView, NbrView, ScalarsT, B, General, Scalars,
                       Model, Src>
        kernel{l.cur, l.old, l.flags, table_, l.nbr, scalars_for(L, true), l.omega,
               Real(force_[0]) * scale, Real(force_[1]) * scale, Real(force_[2]) * scale, scale,
               model};
    kernel.ib = ibm_.field(L);
    kernel.bc_u = l.bc_u;
    kernel.src = src;
    kernel.links = l.links;
    Kokkos::parallel_for("lattiflow::block_stream_collide", Policy(0, Shape::interior * l.nblocks),
                         kernel);
  }

  // IBM force field of level L for its next step (refined_ibm.hpp).
  void ibm_forcing(int L) {
    const Level& l = levels_[L];
    const Real scale = Real(std::ldexp(1.0, -L));
    const Real f[3] = {Real(force_[0]) * scale, Real(force_[1]) * scale, Real(force_[2]) * scale};
    ibm_.forcing(L, l.cur, l.flags, l.nbr, scalars_for(L, true), f, grid(L));
  }

  CellId add_ibm(typename RefinedIbm<S, Exec, Real, B>::MarkerFn markers, double volume,
                 const GeometryOptions& o) {
    const CellId id = add_boundary({BoundaryType::Wall});  // an id only: no cell is marked
    try {
      ibm_.add(id, std::move(markers), volume, o);
    } catch (...) {
      --next_id_;
      throw;
    }
    return id;
  }

  // ---- output ----------------------------------------------------------------
  // Calls fn(block, interior cell, output index, weight) for every pair of a
  // level-L cell and a cell of the uniform level-M grid it overlaps; weight is
  // the fraction of the output cell it covers.
  template <class Fn>
  void for_each_sample(int L, int M, Fn&& fn) const {
    const auto n = grid(M);
    const Level& l = levels_[L];
    for (int b = 0; b < l.nblocks; ++b)
      for (int r = 0; r < Shape::interior; ++r) {
        int x, y, z;
        Shape::coords(r, x, y, z);
        const std::array<int, 3> g = {l.coords[b][0] * kB + x, l.coords[b][1] * kB + y,
                                      l.coords[b][2] * kB + z};
        if (L >= M) {
          const int s = L - M;
          const std::size_t o =
              (std::size_t(g[0] >> s) * n[1] + (g[1] >> s)) * n[2] + (D == 3 ? g[2] >> s : 0);
          fn(b, r, o, std::ldexp(1.0, -D * s));
        } else {
          const int s = M - L, m = 1 << s;
          for (int k = 0; k < (D == 3 ? m : 1); ++k)
            for (int j = 0; j < m; ++j)
              for (int i = 0; i < m; ++i) {
                const std::size_t o = (std::size_t((g[0] << s) + i) * n[1] + ((g[1] << s) + j)) *
                                          n[2] +
                                      (D == 3 ? (g[2] << s) + k : 0);
                fn(b, r, o, 1.0);
              }
        }
      }
  }

 public:  // (CUDA device lambdas may not live in private member functions)
  using HostValues = Kokkos::View<double***, Kokkos::LayoutRight, Kokkos::HostSpace>;

  // A field resampled on the uniform level-M grid: what = 0 density,
  // 1 velocity (dim components), 2 + s scalar s.
  std::vector<double> sample(int M, int what) const {
    require_built(what == 0 ? "density" : what == 1 ? "velocity" : "scalar");
    const auto n = grid(M);
    const std::size_t N = std::size_t(n[0]) * n[1] * n[2];
    const int nc = what == 1 ? D : 1;
    std::vector<double> out(N * nc, 0.0);
    for (int L = 0; L < num_levels(); ++L) {
      const auto hd = block_values(L, what);
      for_each_sample(L, M, [&](int b, int r, std::size_t o, double wgt) {
        for (int c = 0; c < nc; ++c) out[c * N + o] += wgt * hd(b, r, c);
      });
    }
    return out;
  }

  LevelBox level_box(int L) const override {
    require_built("level_box");
    if (L < 0 || L >= num_levels())
      throw std::out_of_range("lattiflow::level_box: level " + std::to_string(L) + " out of range");
    const Level& l = levels_[L];
    LevelBox box;
    std::array<int, 3> hi{0, 0, 0};
    box.lo = {INT_MAX, INT_MAX, D == 3 ? INT_MAX : 0};
    for (const auto& c : l.coords)
      for (int d = 0; d < D; ++d) {
        box.lo[d] = std::min(box.lo[d], c[d] * kB);
        hi[d] = std::max(hi[d], (c[d] + 1) * kB);
      }
    for (int d = 0; d < 3; ++d) box.n[d] = d < D ? hi[d] - box.lo[d] : 1;
    box.owned.assign(std::size_t(box.n[0]) * box.n[1] * box.n[2], 0);
    for_each_box_cell(L, box, [&](int, int, std::size_t o) { box.owned[o] = 1; });
    return box;
  }

  std::vector<double> level_values(int L, int field) const override {
    if (field >= kScalar) info(field - kScalar, "level_values");
    const LevelBox box = level_box(L);
    const std::size_t N = box.owned.size();
    const int nc = field == kVelocity ? D : 1;
    std::vector<double> out(N * nc, 0.0);
    const auto hd = block_values(L, field);
    for_each_box_cell(L, box, [&](int b, int r, std::size_t o) {
      for (int c = 0; c < nc; ++c) out[c * N + o] = hd(b, r, c);
    });
    return out;
  }

  // Values of the interior cells of every block of level L on the host:
  // (block, cell, component); what = -1 cell id, 0 density, 1 velocity,
  // 2 + s scalar s.
  HostValues block_values(int L, int what) const {
    const Level& l = levels_[L];
    ValuesView d("lattiflow::refined_sample", l.nblocks, Shape::interior, 3);
    values_on_device(L, what, d);
    return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d);
  }

  // The same on the device, into d(block, interior cell, component).
  void values_on_device(int L, int what, const ValuesView& d) const {
    {
      const Level& l = levels_[L];
      const FView g = l.cur;
      const FlagView f = l.flags;
      const TableView t = table_;
      // The force of the last step (state_force_), buoyancy included.
      const ScalarsT sc = scalars_for(L, true, true);
      const Real fx = sc.buoy.f0[0], fy = sc.buoy.f0[1], fz = sc.buoy.f0[2];
      const int s = what - 2;
      const double nu = (tau(L) - 0.5) / 3.0, lv = std::ldexp(1.0, -L);
      const FView h = s >= 0 ? l.sc[s].h : FView();
      const auto ib = ibm_.field(L);
      const SrcT src = sources(L, true);  // the sponge of the last step
      Kokkos::parallel_for(
          "lattiflow::refined_sample", Policy(0, Shape::interior * l.nblocks),
          KOKKOS_LAMBDA(const index_t idx) {
            const int b = idx / Shape::interior, r = idx - b * Shape::interior;
            int x, y, z;
            Shape::coords(r, x, y, z);
            double v[3] = {0, 0, 0};
            block_cell_values<S, SS>(g, h, f, t, sc, fx, fy, fz, nu, lv, what,
                                     Shape::index(x, y, z), b, v, ib, src);
            for (int a = 0; a < 3; ++a) d(b, r, a) = v[a];
          });
    }
  }

  int probe_values() const { return 1 + D + int(scalars_.size()); }

  // Values of the probes level by level into out(sample, row, value), with
  // block_cell_values() like density() / velocity() / scalar().
  void record_probes(const std::vector<WhereView>& where, const ProbeView& out,
                     int sample) const {
    for (int L = 0; L < num_levels(); ++L) {
      if (where[L].extent(0) == 0) continue;
      const Level& l = levels_[L];
      const WhereView c = where[L];
      const auto o = Kokkos::subview(out, sample, Kokkos::ALL, Kokkos::ALL);
      const FView g = l.cur, none;
      const FlagView f = l.flags;
      const TableView t = table_;
      // The force of the last step (state_force_), buoyancy included.
      const ScalarsT sc = scalars_for(L, true, true);
      const Real fx = sc.buoy.f0[0], fy = sc.buoy.f0[1], fz = sc.buoy.f0[2];
      const double nu = (tau(L) - 0.5) / 3.0, lv = std::ldexp(1.0, -L);
      const int ns = int(l.sc.size());
      Kokkos::Array<FView, kMaxScalars> hs;
      for (int s = 0; s < ns; ++s) hs[s] = l.sc[s].h;
      const auto ib = ibm_.field(L);
      const SrcT src = sources(L, true);  // the sponge of the last step
      Kokkos::parallel_for(
          "lattiflow::refined_probes", Kokkos::RangePolicy<Exec>(0, c.extent(0)),
          KOKKOS_LAMBDA(const int j) {
            const int k = c(j, 0), p = c(j, 1), b = c(j, 2);
            double v[3] = {0, 0, 0};
            block_cell_values<S, SS>(g, none, f, t, sc, fx, fy, fz, nu, lv, 0, p, b, v);
            o(k, 0) = v[0];
            block_cell_values<S, SS>(g, none, f, t, sc, fx, fy, fz, nu, lv, 1, p, b, v, ib, src);
            for (int a = 0; a < D; ++a) o(k, 1 + a) = v[a];
            for (int s = 0; s < ns; ++s) {
              block_cell_values<S, SS>(g, hs[s], f, t, sc, fx, fy, fz, nu, lv, 2 + s, p, b, v,
                                       NoIbmField{}, src);
              o(k, 1 + D + s) = v[0];
            }
          });
    }
  }

  // Calls fn(block, interior cell, index in the box) for every cell of level L.
  template <class Fn>
  void for_each_box_cell(int L, const LevelBox& box, Fn&& fn) const {
    const Level& l = levels_[L];
    for (int b = 0; b < l.nblocks; ++b)
      for (int r = 0; r < Shape::interior; ++r) {
        int x, y, z;
        Shape::coords(r, x, y, z);
        const int g[3] = {l.coords[b][0] * kB + x - box.lo[0], l.coords[b][1] * kB + y - box.lo[1],
                          D == 3 ? l.coords[b][2] * kB + z - box.lo[2] : 0};
        fn(b, r, (std::size_t(g[0]) * box.n[1] + g[1]) * box.n[2] + g[2]);
      }
  }

  // Set scalar s of level L to equilibrium with the flow's mass flux, for C
  // given per padded cell (vals) or uniformly; both buffers and the stored C.
  void fill_scalar(int L, int s, const CView& vals, double uniform) {
    const Level& l = levels_[L];
    const FView g = l.cur, h = l.sc[s].h, h2 = l.sc[s].h_old;
    const CView c = l.sc[s].c;
    const bool per_cell = vals.data() != nullptr;
    const double scale = std::ldexp(1.0, -L);
    const double fx = force_[0] * scale, fy = force_[1] * scale, fz = force_[2] * scale;
    const SrcT src = sources(L);
    Kokkos::parallel_for(
        "lattiflow::refined_fill_scalar", Policy(0, Shape::cells * l.nblocks),
        KOKKOS_LAMBDA(const index_t idx) {
          const int b = idx / Shape::cells, p = idx - b * Shape::cells;
          double jx = 0, jy = 0, jz = 0;
          for (int i = 0; i < S::Q; ++i) {
            const double gi = g(p, i, b);
            jx += gi * S::cx(i);
            jy += gi * S::cy(i);
            jz += gi * S::cz(i);
          }
          const double ru[3] = {jx - 0.5 * fx, jy - 0.5 * fy, jz - 0.5 * fz};  // rho u from f*
          double cv = per_cell ? double(vals(p, b)) : uniform;
          c(p, b) = Real(cv);
          if (src.scalar.on[s])  // a source term: the populations get C + Q/2 (scalar.hpp fill_scalar)
            cv += 0.5 * double(src.scalar.source(s, p, b, 0, Real(ru[0]), Real(ru[1]), Real(ru[2]),
                                                 Real(cv)));
          for (int i = 0; i < SS::Q; ++i) {
            const double cu = SS::cx(i) * ru[0] + SS::cy(i) * ru[1] + SS::cz(i) * ru[2];
            const Real v = Real(SS::w(i) * (cv + cv * cu / SS::cs2));
            h(p, i, b) = v;
            h2(p, i, b) = v;
          }
        });
    Kokkos::fence();
  }

  // The stored populations of a scalar with a source term hold sum_i h*_i =
  // C + Q/2. When its source changes from `before` to `after` they are shifted
  // by (Q_after - Q_before) / 2, so that the value C (kept in c) does not jump
  // (fields.hpp shift_scalar_source). Every padded cell, like fill_scalar().
  void shift_source(int L, int s, const SrcT& before, const SrcT& after) {
    if (!before.scalar.on[s] && !after.scalar.on[s]) return;
    const Level& l = levels_[L];
    const FView g = l.cur, h = l.sc[s].h, none;
    const CView c = l.sc[s].c;
    const FlagView f = l.flags;
    const TableView t = table_;
    const ScalarsT sc = scalars_for(L, true, true);  // the force of the stored populations
    const SrcT out = sources(L, true);
    const Real fx = sc.buoy.f0[0], fy = sc.buoy.f0[1], fz = sc.buoy.f0[2];
    const double nu = (tau(L) - 0.5) / 3.0, lv = std::ldexp(1.0, -L);
    const auto ib = ibm_.field(L);
    Kokkos::parallel_for(
        "lattiflow::refined_shift_source", Policy(0, Shape::cells * l.nblocks),
        KOKKOS_LAMBDA(const index_t idx) {
          const int b = idx / Shape::cells, p = idx - b * Shape::cells;
          if (is_boundary(f(p, b))) return;
          double r[3], v[3];
          block_cell_values<S, SS>(g, none, f, t, sc, fx, fy, fz, nu, lv, 0, p, b, r);
          block_cell_values<S, SS>(g, none, f, t, sc, fx, fy, fz, nu, lv, 1, p, b, v, ib, out);
          const Real jx = Real(r[0] * v[0]), jy = Real(r[0] * v[1]), jz = Real(r[0] * v[2]);
          const Real cv = c(p, b);
          Real d = 0;
          if (after.scalar.on[s]) d += after.scalar.source(s, p, b, 0, jx, jy, jz, cv);
          if (before.scalar.on[s]) d -= before.scalar.source(s, p, b, 0, jx, jy, jz, cv);
          d *= Real(0.5);
          LATTIFLOW_UNROLL
          for (int i = 0; i < SS::Q; ++i) h(p, i, b) += scalar_feq<SS>(i, d, jx, jy, jz);
        });
  }

 private:
  Config cfg_;
  std::array<int, 3> nb_{};  // level-0 blocks per direction
  TableView table_;
  typename TableView::host_mirror_type table_host_;
  int next_id_ = 1;
  int next_porous_ = kFirstPorousId;
  GeometryFn geometry_;
  std::map<CellId, VectorFn> profiles_;  // inlet profiles (set_boundary_profile)
  std::vector<Level> levels_;
  bool has_boundaries_ = false;
  std::array<double, 3> force_{0.0, 0.0, 0.0};
  // The level-0 force model that goes with the stored populations f*: that of
  // the last step, or of set_uniform. The outputs (velocity(), probes) subtract
  // half of it, not of the force set now (it may have changed since).
  Buoyancy<Real> state_force_;
  // Uniform target velocity of the sponge (set_sponge), now and with the
  // stored populations (see Level::sponge_state).
  double sponge_u_[3] = {0.0, 0.0, 0.0}, sponge_u_state_[3] = {0.0, 0.0, 0.0};
  RefinedIbm<S, Exec, Real, B> ibm_;  // immersed bodies (refined_ibm.hpp)
  std::vector<WallBody> wall_bodies_;  // resting bodies with an interpolated wall (refined_links.hpp)
  mutable std::map<std::pair<int, int>, WallRaster> wall_rasters_;  // (body, level), during build()
  std::array<double, 3> gravity_{0.0, 0.0, 0.0};
  std::vector<ScalarInfo> scalars_;
  long long time_step_ = 0;
  double last_seconds_ = 0.0, last_mlups_ = 0.0;
  std::map<std::pair<int, int>, ValuesView> out_;  // device_density() etc.: (what, level)
};

// Factory for one lattice: picks the precision, device and block size.
// Instantiated once per lattice in src/refined_<lattice>.cpp.
template <class Stencil, class Real, int B>
std::unique_ptr<RefinedSolver> make_refined_for(const Config& cfg, Device device) {
  if (device == Device::GPU) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    return std::make_unique<RefinedKokkosSolver<Stencil, Kokkos::DefaultExecutionSpace, Real, B>>(
        cfg, Device::GPU);
#else
    throw std::runtime_error(
        "lattiflow: device=GPU was requested, but this build of Lattiflow has no GPU support "
        "(its Kokkos has no CUDA, HIP or SYCL backend). Use device=CPU or Auto, or build Lattiflow "
        "with a GPU backend: see \"Installation\" in the readme.");
#endif
  }
  return std::make_unique<RefinedKokkosSolver<Stencil, Kokkos::DefaultHostExecutionSpace, Real, B>>(
      cfg, Device::CPU);
}

template <class Stencil>
std::unique_ptr<RefinedSolver> make_refined(const Config& cfg, Device device, int block_size) {
  const bool single = cfg.precision == Precision::Single;
  switch (block_size) {
    case 16:
      return single ? make_refined_for<Stencil, float, 16>(cfg, device)
                    : make_refined_for<Stencil, double, 16>(cfg, device);
    case 32:
      return single ? make_refined_for<Stencil, float, 32>(cfg, device)
                    : make_refined_for<Stencil, double, 32>(cfg, device);
    case 64:
      return single ? make_refined_for<Stencil, float, 64>(cfg, device)
                    : make_refined_for<Stencil, double, 64>(cfg, device);
  }
  throw std::invalid_argument("lattiflow: block_size must be 16, 32 or 64 (got " +
                              std::to_string(block_size) + ")");
}

}  // namespace lattiflow::detail