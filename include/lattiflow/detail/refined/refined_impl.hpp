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
//   refined_post.hpp     derived fields and reductions on the grid of one level
//   refined_force.hpp    force and torque on a bounce-back wall (momentum exchange)
//   refined_porous_force.hpp  force and torque on the medium of a porous zone
//   refined_ibm.hpp      immersed (IBM) bodies on their level
//   refined_links.hpp    resting bodies with an interpolated wall (link fractions)
//   refined_rebuild.hpp  new blocks during a run (refined_store.hpp: the memory kept for them)
//   refined_follow.hpp   adaptive refinement: where which level is wanted
//   refined_phase_follow.hpp  the same for two fluids: the finest level around the interface
//   refined_phase.hpp    two fluids (phase field), the interface on the finest level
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
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/detail/output/checkpoint.hpp"
#include "lattiflow/detail/refined/level_coupling.hpp"
#include "lattiflow/detail/refined/refined_blocks.hpp"
#include "lattiflow/detail/refined/refined_force.hpp"
#include "lattiflow/detail/refined/refined_layout.hpp"
#include "lattiflow/detail/refined/refined_links.hpp"
#include "lattiflow/detail/refined/refined_moments.hpp"
#include "lattiflow/detail/refined/refined_output.hpp"
#include "lattiflow/detail/refined/refined_porous_force.hpp"
#include "lattiflow/detail/refined/refined_post.hpp"
#include "lattiflow/detail/refined/refined_step.hpp"
#include "lattiflow/detail/refined/refined_store.hpp"
#include "lattiflow/detail/refined/refined_weno.hpp"
#include "lattiflow/detail/bodies/ibm.hpp"
#include "lattiflow/detail/bodies/porous_motion.hpp"
#include "lattiflow/detail/bodies/spring.hpp"
#include "lattiflow/detail/cell/boundary.hpp"
#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/cell/collision.hpp"
#include "lattiflow/detail/cell/equilibrium.hpp"
#include "lattiflow/detail/cell/flow_cell.hpp"
#include "lattiflow/detail/cell/forcing.hpp"
#include "lattiflow/detail/cell/grid.hpp"
#include "lattiflow/detail/cell/link_flux.hpp"
#include "lattiflow/detail/refined/refined_formula.hpp"
#include "lattiflow/detail/cell/moments.hpp"
#include "lattiflow/detail/cell/phase_field.hpp"
#include "lattiflow/detail/cell/scalar.hpp"
#include "lattiflow/detail/cell/stencils.hpp"
#include "lattiflow/detail/cell/step_cells.hpp"
#include "lattiflow/detail/output/derivatives.hpp"
#include "lattiflow/detail/output/reductions.hpp"
#include "lattiflow/detail/uniform/fields.hpp"
#include "lattiflow/refined.hpp"

namespace lattiflow::detail {

template <class Real>
struct PhaseBulk;  // refined_phase.hpp
template <int D>
struct TransferPlan;  // refined_rebuild.hpp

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
  // (record, moment). A CPU reads whole records: there the moments of a record lie side by side.
  using MView = Kokkos::View<Real**, std::conditional_t<kOnCpu<Exec>, Kokkos::LayoutRight, Kokkos::LayoutLeft>,
                             DeviceT>;
  using FileRecords = Kokkos::View<Real**, Kokkos::LayoutLeft, Kokkos::HostSpace>;  // in a checkpoint
  using CellList = Kokkos::View<int**, Kokkos::LayoutLeft, DeviceT>;    // (record, cell/block)
  using IndexList = Kokkos::View<index_t*, DeviceT>;
  using NbrView = Kokkos::View<int**, Kokkos::LayoutLeft, DeviceT>;     // (direction, block)
  using CView = Kokkos::View<Real**, Kokkos::LayoutLeft, DeviceT>;      // (cell, block)
  using BlockInts = Kokkos::View<int*, DeviceT>;                        // (block)
  using SS = ScalarLattice<S>;
  using ScalarsT = BlockScalars<Real, FView, CView>;
  using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>;
  using Key = BlockKey;  // level, bx, by, bz
  using ValuesView = Kokkos::View<double***, Kokkos::LayoutRight, DeviceT>;  // (block, cell, comp)
  using StateView = Kokkos::View<double***, Kokkos::LayoutLeft, DeviceT>;  // (cell, rho u_a, block)
  // Probe cells found in the block tree: per level, (output row, padded cell,
  // block) of the cells that level owns; probe series (sample, row, value).
  using Weno = RefinedWeno<D, B, Real, Exec, FView, CView, NbrView, TableView>;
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
    check_hrr(cfg_);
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
  // The force and the viscosity set now go with the stored populations.
  void mark_state() {
    state_force_ = buoyancy();
    state_tau_ = cfg_.tau;
    set_at_ = time_step_;
  }
  double state_viscosity(int level) const { return std::ldexp(state_tau_ - 0.5, level) / 3.0; }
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
    std::size_t blocks = 0, fv = 0, bounded = 0;
    bool eddy = false;  // eddy diffusivity of a finite-volume scalar
    for (const auto& l : levels_) blocks += std::size_t(l.nblocks);
    for (const auto& s : scalars_) fv += s.fv;
    for (const auto& s : scalars_) bounded += s.bounded();
    for (const auto& s : scalars_) eddy = eddy || (s.fv && s.prandtl > 0.0);
    const std::size_t lattice = (scalars_.size() - fv) * (2 * SS::Q + 1) + fv;  // values per cell
    const std::size_t ids = has_boundaries_ ? 2 : 1;
    const std::size_t two = two_.on && !levels_.empty() ? levels_.back().nblocks : 0;  // two fluids
    return two * Shape::cells * (2 * S::Q + 1) * sizeof(Real) +
           blocks * (Shape::cells * (2 * S::Q * sizeof(Real) + ids + lattice * sizeof(Real)) +
                     (fv > 0 ? Weno::bytes_per_block(int(fv), int(bounded), eddy) : 0));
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
    for (const auto& w : wall_bodies_)
      if (w.id == id) require_at_rest(b);
    const bool profile = table_host_(id).profile;  // set_boundary_profile() stays
    table_host_(id) = make_bc_entry<Real>(b, D);
    table_host_(id).profile = profile && b.type == BoundaryType::Velocity;
    Kokkos::deep_copy(table_, table_host_);
    two_.new_table = true;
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
    if (ibm_.has(id)) {  // a shape that moves: no cells, its values are with the body
      const BcEntry<Real> e = make_porous_entry<Real>(z);
      BcEntry<double> zone;
      zone.porosity = e.porosity;
      zone.inv_k = e.inv_k;
      zone.fe = e.fe;
      return ibm_.set_zone(id, zone);
    }
    table_host_(id) = make_porous_entry<Real>(z);
    Kokkos::deep_copy(table_, table_host_);
  }

  // A porous zone that no cell holds yet becomes a porous shape that moves (a body without
  // markers on one level, refined_porous_motion.hpp).
  void move_porous(CellId id, const PorousCoverage& cover, const GeometryOptions& o) override {
    if (id < kFirstPorousId || id >= next_porous_ || ibm_.has(id))
      throw std::invalid_argument("lattiflow::RefinedSolver::move_porous: id " +
                                  std::to_string(int(id)) + " is not a porous zone at rest");
    const BcEntry<Real> e = table_host_(id);
    BcEntry<double> zone;
    zone.porosity = e.porosity;
    zone.inv_k = e.inv_k;
    zone.fe = e.fe;
    ibm_.add_porous(id, zone, PorousCoverageGrid{cover.n, cover.spacing, cover.origin, cover.centre, cover.values}, o);
    table_host_(id) = BcEntry<Real>{};
    Kokkos::deep_copy(table_, table_host_);
  }
  void set_porous_coverage(CellId id, const PorousCoverage& cover) override {
    ibm_.set_coverage(id, PorousCoverageGrid{cover.n, cover.spacing, cover.origin, cover.centre, cover.values});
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
      if (r.id == kFluid || (r.id >= next_id_ && !(r.id >= kFirstPorousId && r.id < next_porous_)))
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
    try {
      create_levels(leaves);
      fill_profiles();
      std::vector<std::vector<std::array<int, 3>>> coords;
      for (const auto& l : levels_) coords.push_back(l.coords);
      using Change = typename RefinedIbm<S, Exec, Real, B>::Change;
      if (refinement.adaptive) ibm_.at_next_change(Change::Later);
      ibm_.built(coords, nb_);
      fill_flow({}, 1.0, 0.0, 0.0, 0.0);
      restart_ = [this] { fill_flow({}, 1.0, 0.0, 0.0, 0.0); };
      if (two_.on) set_phase({}, {});
      for (int s = 0; s < int(scalars_.size()); ++s) alloc_scalar(s);  // added before build()
      for (int s = 0; s < int(scalars_.size()); ++s) set_scalar_uniform(0.0, s);
    } catch (...) {  // e.g. a wall on a level edge: not built, so that later calls say so
      levels_.clear();
      fv_ = Weno{};
      wall_rasters_.clear();
      ibm_.unbuild();
      throw;
    }
  }

  // New blocks during a run: refined_rebuild.hpp
  RebuildReport rebuild(const Refinement& refinement, bool always) override;
  RebuildReport change_blocks(BlockTree<D>& tree, bool always);
  void can_change(const char* call) const;
  // Adaptive refinement, the levels follow the flow: refined_follow.hpp
  void set_adaptive_refinement(const AdaptiveRefinement& rule) override;
  bool adaptive_start() override;
  AdaptiveReport adaptive_report() const override { return follow_.report; }
  std::vector<RefineBox> find_boxes();
  void shapes_at_rest(const AdaptiveRefinement& r, std::vector<BlockKey>& keep) const;
  std::vector<std::pair<CellId, RefineBox>> shape_boxes() const;
  std::string not_on_its_level(int k) const;
  bool follow_flow();
  void advance_following(int steps);
  void save_blocks(CheckpointWriter& w) const;
  void load_blocks(CheckpointReader& r);

  // Two fluids (phase field), 2D: refined_phase.hpp, compiled in units of their own.
  struct Level;
  void add_phase_field(const PhaseField& p) override;
  bool has_phase_field() const override { return two_.on; }
  void set_phase(const ScalarFn& phi, const ScalarFn& pressure) override;
  std::vector<double> phase(int level) const override;
  std::vector<double> pressure(int level) const override;
  double light_fluid() const;
  void check_two_fluids() const;
  // The inputs at the time t of a step of level 0: 0 those of the last step (TwoFluids::last), later
  // those set now; a force that changed goes linearly from one to the other.
  PhaseParams<Real> phase_params(int L, double t) const;
  PhaseBulk<Real> phase_bulk(int L, int f, double t) const;
  void keep_phase_inputs();
  CollisionModel<Real> phase_model() const { return {cfg_.collision, Real(cfg_.trt_lambda)}; }
  std::array<double, 2> phase_sums(const Level& l) const;
  void keep_light();
  void phase_step(int L, Real w, double t);
  void advance_two_fluids(int steps);
  void phase_values(int L, int what, const ValuesView& d) const;
  // Their blocks follow the interface: refined_phase_follow.hpp. PhaseMoves: the lists of
  // change_blocks() for one level. PhaseRoom: h, h_old and phi of the finest level, with room for
  // more blocks.
  struct PhaseMoves {
    BlockInts from;
    Kokkos::View<int* [1 + (1 << D)], Kokkos::LayoutRight, DeviceT> mean;
    Kokkos::View<int* [3 + 2 * D], Kokkos::LayoutRight, DeviceT> refine;
    Kokkos::View<int* [2], Kokkos::LayoutRight, DeviceT> blocks;
    CellList cells, before;
    MView mom;
  };
  struct PhaseRoom {
    FView h[2];
    CView phi[2];
  };
  void find_interface(int L, int first);
  void phase_blocks(const ScalarFn& phi);
  void phase_transfer(const TransferPlan<D>& plan, const std::vector<PhaseMoves>& moves, PhaseRoom& room,
                      std::vector<Level>& next);
  void phase_fill(int L, const PhaseMoves& moves, const Level& old, Level& next);
  void need_two_fluids(const char* what) const {
    if (!two_.on)
      throw std::logic_error(std::string("lattiflow::") + what + ": call add_phase_field() first");
  }
  void no_two_fluids(const std::string& what) const {
    if (two_.on)
      throw std::logic_error("lattiflow::" + what +
                             ": not available with a phase field on a refined grid yet");
  }

  void set_uniform(double rho, double ux, double uy, double uz) override {
    require_built("set_uniform");
    no_two_fluids("set_uniform (use set_phase)");
    fill_flow({}, rho, ux, uy, D == 2 ? 0.0 : uz);
    restart_ = [this, rho, ux, uy, uz] { set_uniform(rho, ux, uy, uz); };
  }

  void set_fields(const ScalarFn& rho, const VectorFn& u) override {
    require_built("set_fields");
    no_two_fluids("set_fields (use set_phase)");
    if (!rho || !u) throw std::invalid_argument("lattiflow::set_fields: empty function");
    std::vector<StateView> cells;
    for (int L = 0; L < num_levels(); ++L) {
      std::vector<double> x, y, z;
      cell_centres(L, x, y, z);
      std::vector<double> r(x.size()), v(3 * x.size(), 0.0);
      rho(x.size(), x.data(), y.data(), z.data(), r.data());
      u(x.size(), x.data(), y.data(), z.data(), v.data());
      StateView d("lattiflow::refined_init", Shape::cells, 4, levels_[L].nblocks);
      auto h = Kokkos::create_mirror_view(d);
      for (int b = 0; b < levels_[L].nblocks; ++b)
        for (int p = 0; p < Shape::cells; ++p) {
          const std::size_t k = std::size_t(b) * Shape::cells + p;
          h(p, 0, b) = r[k];
          for (int c = 0; c < D; ++c) h(p, 1 + c, b) = v[3 * k + c];
        }
      Kokkos::deep_copy(d, h);
      cells.push_back(d);
    }
    fill_flow(cells, 1.0, 0.0, 0.0, 0.0);
    restart_ = [this, rho, u] { set_fields(rho, u); };
  }

  // ---- full state ----------------------------------------------------------
  // On the uniform grid of the finest level M: the stored populations f* (or h*)
  // of the cell that owns each cell, not rescaled between levels.
  std::vector<double> populations(int which) const override {
    require_built("populations");
    if (which >= 0) no_populations(which, "populations");
    const int M = num_levels() - 1, q = which < 0 ? S::Q : SS::Q;
    const auto n = grid(M);
    std::vector<double> out(std::size_t(n[0]) * n[1] * n[2] * q);
    for (int L = 0; L <= M; ++L) {
      const Level& l = levels_[L];
      const auto g =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), which < 0 ? l.cur : l.sc[which].h);
      for_each_sample(L, M, [&](int b, int r, std::size_t o, double) {
        int x, y, z;
        Shape::coords(r, x, y, z);
        for (int i = 0; i < q; ++i) out[o * q + i] = g(Shape::index(x, y, z), i, b);
      });
    }
    return out;
  }

  // Every padded cell gets the mean over the cells of the finest grid that it
  // covers (halo cells too: the interface records are pulled from them).
  void set_populations(const std::vector<double>& values, int which) override {
    no_two_fluids("set_populations (use set_phase)");
    require_built("set_populations");
    if (which >= 0) no_populations(which, "set_populations");
    if (which >= 0 && reactions_on())
      throw std::logic_error("lattiflow::set_populations: not for a scalar while a reaction is set "
                             "(set_reaction)");
    const int M = num_levels() - 1, q = which < 0 ? S::Q : SS::Q;
    const auto n = grid(M);
    if (values.size() != std::size_t(n[0]) * n[1] * n[2] * q)
      throw std::invalid_argument("lattiflow::set_populations: got " +
                                  std::to_string(values.size()) + " values, expected nx*ny*nz*" +
                                  std::to_string(q) + " on the finest level's grid (" +
                                  std::to_string(n[0]) + ", " + std::to_string(n[1]) + ", " +
                                  std::to_string(n[2]) + ")");
    for (int L = 0; L <= M; ++L) {
      Level& l = levels_[L];
      const FView dst = which < 0 ? l.cur : l.sc[which].h;
      auto h = Kokkos::create_mirror_view(dst);
      const int m = 1 << (M - L), mz = D == 3 ? m : 1;
      const auto nl = grid(L);
      const double w = std::ldexp(1.0, -D * (M - L));
      for (int b = 0; b < l.nblocks; ++b)
        for (int p = 0; p < Shape::cells; ++p) {
          const int c[3] = {p % kP - 1, (p / kP) % kP - 1, D == 3 ? p / (kP * kP) - 1 : 0};
          int g[3] = {0, 0, 0};
          for (int d = 0; d < D; ++d) g[d] = (l.coords[b][d] * kB + c[d] + nl[d]) % nl[d] * m;
          const auto at = [&](int i, int j, int k) {
            return &values[((std::size_t(g[0] + i) * n[1] + g[1] + j) * n[2] + g[2] + k) * q];
          };
          const double* first = at(0, 0, 0);
          for (int a = 0; a < q; ++a) {
            double mean = 0.0;  // of the differences: exact when the values are equal
            for (int i = 0; i < m; ++i)
              for (int j = 0; j < m; ++j)
                for (int k = 0; k < mz; ++k) mean += w * (at(i, j, k)[a] - first[a]);
            h(p, a, b) = Real(first[a] + mean);
          }
        }
      Kokkos::deep_copy(dst, h);
    }
    for (int L = 0; L <= M; ++L) {  // the interface records are pulled from the old buffer
      const Level& l = levels_[L];
      if (which < 0)
        Kokkos::deep_copy(l.old, l.cur);
      else
        Kokkos::deep_copy(l.sc[which].h_old, l.sc[which].h);
    }
    if (which < 0) {
      if (any_fv()) update_fv_force(false);
      force_known_ = shear_known_ = false;
      restart_ = nullptr;
      mark_state();  // the outputs read f* with the force set now
      sync_sponge_state();
      init_moments();
    } else {
      for (int L = 0; L <= M; ++L) scalar_from_populations(L, which);
      init_scalar_moments(which);
    }
  }

  // The rows of mom_new that belong to fluid cells, with their cells on the
  // grid of the level (the records of boundary cells never change).
  std::vector<std::array<int, 3>> interface_cells(int level) const override {
    const Level& l = levels_[built_level(level, "interface_cells")];
    const auto n = grid(level);
    const auto cells = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), l.mom_cells);
    std::vector<std::array<int, 3>> out;
    for (int k : fluid_records(level)) {
      const int p = cells(k, 0), b = cells(k, 1);
      const int c[3] = {p % kP - 1, (p / kP) % kP - 1, D == 3 ? p / (kP * kP) - 1 : 0};
      std::array<int, 3> g{0, 0, 0};
      for (int d = 0; d < D; ++d) g[d] = (l.coords[b][d] * kB + c[d] + n[d]) % n[d];
      out.push_back(g);
    }
    return out;
  }

  std::vector<double> interface_records(int level) const override {
    const Level& l = levels_[built_level(level, "interface_records")];
    const auto rec = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), l.mom_new);
    const int nv = kMoments<D> + int(l.sc.size()) * kScalarMoments<D>;
    std::vector<double> out;
    for (int k : fluid_records(level))
      for (int j = 0; j < nv; ++j) out.push_back(rec(k, j));
    return out;
  }

  void set_interface_records(int level, const std::vector<double>& values) override {
    const Level& l = levels_[built_level(level, "set_interface_records")];
    const std::vector<int> rows = fluid_records(level);
    const std::size_t nv = kMoments<D> + l.sc.size() * kScalarMoments<D>;
    if (values.size() != rows.size() * nv)
      throw std::invalid_argument("lattiflow::set_interface_records: got " +
                                  std::to_string(values.size()) + " values, expected " +
                                  std::to_string(rows.size()) + " cells x " + std::to_string(nv));
    const auto rec = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), l.mom_new);
    for (std::size_t k = 0; k < rows.size(); ++k)
      for (std::size_t j = 0; j < nv; ++j) rec(rows[k], j) = Real(values[k * nv + j]);
    Kokkos::deep_copy(l.mom_new, rec);
  }

  void set_tau(double tau_0) override {
    if (!(tau_0 > 0.5))
      throw std::invalid_argument("lattiflow::set_tau: tau must be > 0.5 (got " +
                                  std::to_string(tau_0) + ")");
    cfg_.tau = tau_0;
    for (int L = 0; L < num_levels(); ++L) levels_[L].omega = Real(1.0 / tau(L));
  }

  void set_scalar_diffusivity(int s, double diffusivity) override {
    if (!(diffusivity > 0.0))
      throw std::invalid_argument("lattiflow::set_scalar_diffusivity: diffusivity must be > 0");
    if (info(s, "set_scalar_diffusivity").fv)
      fv_check_diffusivity(diffusivity, "set_scalar_diffusivity");
    scalars_[s].diffusivity = diffusivity;
  }

  // F / (2 rho) of cell (p, b), buoyancy included (sc.buoy.f0 holds the body force).
  KOKKOS_INLINE_FUNCTION static void half_force(const ScalarsT& sc, int nb, int p, int b,
                                                double rho, double& hx, double& hy, double& hz) {
    double f[3] = {double(sc.buoy.f0[0]), double(sc.buoy.f0[1]), double(sc.buoy.f0[2])};
    for (int s = 0; s < nb; ++s)
      for (int a = 0; a < 3; ++a) f[a] += double(sc.buoy.b[s][a]) * double(sc.c[s](p, b));
    hx = 0.5 * f[0] / rho;
    hy = 0.5 * f[1] / rho;
    hz = 0.5 * f[2] / rho;
  }

  // The given force per cell (set_body_force_field) of cell (p, b), over 2 rho.
  template <class Src>
  KOKKOS_INLINE_FUNCTION static void add_half_field(const Src& src, int p, int b, double rho,
                                                    double& hx, double& hy, double& hz) {
    double f[3] = {0, 0, 0};
    src.sponge.add_field(p, b, 0, f[0], f[1], f[2]);
    hx += 0.5 * f[0] / rho;
    hy += 0.5 * f[1] / rho;
    hz += 0.5 * f[2] / rho;
  }

  // Both population buffers of every level at the equilibrium of (rho, u):
  // uniform, or per padded cell of each level when `cells` is not empty. Starts
  // the run again (time step 0). The current buffer holds rho u + F/2, after the
  // collision; the old one rho u - F/2, what that collision started from: the
  // interface records are pulled from it (init_moments()).
  // A force that reads the flow: the first pass gives the velocity, the second one the force with it.
  void fill_flow(const std::vector<StateView>& cells, double rho0, double ux0, double uy0,
                 double uz0) {
    for (int L = 0; L < num_levels(); ++L) fill_sources(L, 0.0);
    fill_levels(cells, rho0, ux0, uy0, uz0);
    if (!has_force_formula()) return;
    start_force(0.0);
    fill_levels(cells, rho0, ux0, uy0, uz0);
  }
  void fill_levels(const std::vector<StateView>& cells, double rho0, double ux0, double uy0,
                   double uz0) {
    const bool per_cell = !cells.empty();
    ibm_.clear_field();
    if (any_fv()) update_fv_force(true);
    for (int L = 0; L < num_levels(); ++L) store_scalar_values(L);
    for (int L = 0; L < num_levels(); ++L) {
      Level& l = levels_[L];
      FView a = l.cur, b = l.old;
      const FlagView flags = l.flags;
      const StateView in = per_cell ? cells[L] : StateView();
      // The outputs read the stored f* as rho u = j* - F/2: store
      // f^eq(rho, u + F/(2 rho)) in fluid cells (as fields.hpp fill_uniform),
      // with the level's force F: body force and buoyancy (not the IBM force).
      // Porous cells: j* = rho u (1 - a - b |u|) + eps F/2 (fields.hpp
      // add_half_force, with the level's viscosity and permeability).
      const double half = std::ldexp(0.5, -L);
      const double f0 = force_[0], f1 = force_[1], f2 = force_[2];
      const ScalarsT sc = scalars_for(L, true);
      const int nb = std::min(sc.n_buoyant, sc.n);  // sc.n = 0 during build()
      const TableView table = table_;
      const double lev = std::ldexp(1.0, -L), nu = (tau(L) - 0.5) / 3.0;
      const SrcT src = sources(L);  // the force per cell and the sponge
      Kokkos::parallel_for(
          "lattiflow::refined_fill", Policy(0, Shape::cells * l.nblocks),
          KOKKOS_LAMBDA(const index_t idx) {
            const int blk = idx / Shape::cells, p = idx - blk * Shape::cells;
            const CellId id = flags(p, blk);
            const bool fluid = !is_boundary(id) && id < kFirstPorousId;
            const double rho = per_cell ? in(p, 0, blk) : rho0, scale = half / rho;
            const double ux = per_cell ? in(p, 1, blk) : ux0, uy = per_cell ? in(p, 2, blk) : uy0,
                         uz = per_cell ? in(p, 3, blk) : uz0;
            double hx = f0 * scale, hy = f1 * scale, hz = f2 * scale;
            if (nb > 0) half_force(sc, nb, p, blk, rho, hx, hy, hz);
            add_half_field(src, p, blk, rho, hx, hy, hz);
            double vx = fluid ? ux + hx : ux, vy = fluid ? uy + hy : uy,
                   vz = fluid ? uz + hz : uz;
            if (id >= kFirstPorousId) {
              const auto e = table(id);
              const double eps = e.porosity;
              const double um = Kokkos::sqrt(ux * ux + uy * uy + uz * uz);
              double h3[3] = {hx, hy, hz}, nuk = nu * double(e.inv_k) * lev * lev;
              const double sig = src.sponge.template sigma<double>(p, blk, 0);
              if (sig > 0.0) {
                double ut[3];
                src.sponge.target(p, blk, 0, ut);
                sponge_porous(sig, ut, 0.5, eps, h3, nuk);  // F / (2 rho): density 1/2
              }
              const double keep = 1.0 - 0.5 * eps * (nuk + double(e.fe) * lev * um);
              vx = ux * keep + eps * h3[0];
              vy = uy * keep + eps * h3[1];
              vz = uz * keep + eps * h3[2];
            }
            LATTIFLOW_UNROLL
            for (int i = 0; i < S::Q; ++i) {
              a(p, i, blk) = Real(feq<S, double>(i, rho, vx, vy, vz));
              b(p, i, blk) = Real(feq<S, double>(i, rho, 2 * ux - vx, 2 * uy - vy, 2 * uz - vz));
            }
          });
      // In a sponge layer the force of that collision includes the sponge
      // force of this u, -sig rho (u - ut) (fields.hpp add_half_force).
      if (sponge_on() || rotation_on()) {
        Kokkos::parallel_for(
            "lattiflow::refined_fill_sponge", Policy(0, Shape::cells * l.nblocks),
            KOKKOS_LAMBDA(const index_t idx) {
              const int blk = idx / Shape::cells, p = idx - blk * Shape::cells;
              const CellId id = flags(p, blk);
              const SpongeCell<Real> sp = src.cell_all(p, blk);
              const double sig = double(sp.sig);
              if (is_boundary(id) || id >= kFirstPorousId || !(sig > 0.0)) return;
              const double ut[3] = {double(sp.ut[0]), double(sp.ut[1]), double(sp.ut[2])};
              const double rho = per_cell ? in(p, 0, blk) : rho0, scale = half / rho;
              const double ux = per_cell ? in(p, 1, blk) : ux0, uy = per_cell ? in(p, 2, blk) : uy0,
                           uz = per_cell ? in(p, 3, blk) : uz0;
              double hx = f0 * scale, hy = f1 * scale, hz = f2 * scale;
              if (nb > 0) half_force(sc, nb, p, blk, rho, hx, hy, hz);
              add_half_field(src, p, blk, rho, hx, hy, hz);
              double w[6], wq[3];
              for (int a = 0; a < 6; ++a) w[a] = sp.w[a];
              const double q[3] = {ux - ut[0], uy - ut[1], uz - ut[2]};
              drag_matrix(w, q, wq);
              const double vx = ux + hx - 0.5 * sig * wq[0];
              const double vy = uy + hy - 0.5 * sig * wq[1];
              const double vz = uz + hz - 0.5 * sig * wq[2];
              LATTIFLOW_UNROLL
              for (int i = 0; i < S::Q; ++i) {
                a(p, i, blk) = Real(feq<S, double>(i, rho, vx, vy, vz));
                b(p, i, blk) = Real(feq<S, double>(i, rho, 2 * ux - vx, 2 * uy - vy, 2 * uz - vz));
              }
            });
      }
    }
    mark_state();
    sync_sponge_state();
    shear_known_ = false;
    init_moments();
    const int nsc = int(levels_[0].sc.size());  // none yet during build()
    with_reactions(kAllScalars, [&] {
      for (int s = 0; s < nsc; ++s)
        for (int L = 0; L < num_levels() && !scalars_[s].fv; ++L) fill_scalar(L, s, levels_[L].sc[s].c, 0.0);
    });
    for (int s = 0; s < nsc; ++s)
      if (!scalars_[s].fv) init_scalar_moments(s);
    time_step_ = 0;
  }

  void set_body_force(double fx, double fy, double fz) override {
    force_ = {fx, fy, D == 3 ? fz : 0.0};
  }

  void set_body_force_field(const VectorFn& fn) override {
    require_built("set_body_force_field");
    const auto f = vector_cells(fn, "set_body_force_field: the force");
    const bool any = any_nonzero(f);
    force_fn_ = any ? fn : VectorFn();
    for (int L = 0; L < num_levels(); ++L)  // new views: the state keeps the old ones
      for (int a = 0; a < D; ++a)
        (has_force_formula() ? levels_[L].base : given_force(levels_[L])).f[a] =
            any ? to_cells(L, f[L], std::ldexp(1.0, -L), "lattiflow::refined_body_force", a, 3)
                : CView();
    Kokkos::fence();
  }
  void set_body_force_formula(const std::vector<Formula>& force) override {
    require_built("set_body_force_formula");
    no_two_fluids("set_body_force_formula");
    check_force_formula(force, D, int(scalars_.size()));
    for (const Formula& f : force)
      for (int s = 0; s < int(scalars_.size()); ++s)
        if (scalars_[s].fv && formula_names(f, s)) no_fv_force("set_body_force_formula");
    change_force([&] { force_formula_ = force; });
  }

  // ---- immersed bodies (refined_ibm.hpp) ------------------------------------
  CellId add_geometry(const Mesh& mesh, const GeometryOptions& o) override {
    if (D != 3)
      throw std::invalid_argument("lattiflow::RefinedSolver::add_geometry: a Mesh needs a 3D "
                                  "lattice (use a Polygon in 2D)");
    if (mesh.triangles.empty()) throw std::invalid_argument("lattiflow: empty mesh");
    if (is_wall_body(o)) return add_wall_body(mesh, o);
    return add_ibm(
        [mesh, pl = o.placement](double f) {
          Placement p = pl;
          p.scale *= f;
          for (double& v : p.offset) v *= f;
          return make_markers(mesh, p, kIbmSpacing, kIbmRetraction);
        },
        inside_cells(mesh, o.placement), o);
  }

  CellId add_geometry(const Polygon& poly, const GeometryOptions& o) override {
    if (D != 2)
      throw std::invalid_argument("lattiflow::RefinedSolver::add_geometry: a Polygon needs a 2D "
                                  "lattice (use a Mesh in 3D)");
    if (poly.points.size() < 3)
      throw std::invalid_argument("lattiflow: a polygon needs at least 3 points");
    if (is_wall_body(o)) return add_wall_body(poly, o);
    return add_ibm(
        [poly, pl = o.placement](double f) {
          Placement p = pl;
          p.scale *= f;
          for (double& v : p.offset) v *= f;
          return make_markers(poly, p, kIbmSpacing, kIbmRetraction);
        },
        inside_cells(poly, o.placement), o);
  }

  // An IBM body: the force sums of its level (refined_ibm.hpp). A boundary id
  // of the geometry: momentum exchange over its links on every level
  // (refined_force.hpp), from the populations at the end of the last level-0
  // step. A level-L link carries 2^(-dim L) of the mass of a level-0 link,
  // 2^L times per level-0 step: factor 2^(-(dim - 1) L) to level-0 units.
  std::array<double, 6> boundary_force(CellId id, std::array<double, 3> centre) const override {
    no_two_fluids("boundary_force");
    if (ibm_.has(id)) return ibm_.force(id, centre);
    if (id >= kFirstPorousId && id < next_porous_) return porous_force(id, centre);
    if (!is_boundary(id) || id >= next_id_)
      throw std::invalid_argument("lattiflow::RefinedSolver::boundary_force: id " +
                                  std::to_string(int(id)) +
                                  " is neither a boundary registered with add_boundary() nor a "
                                  "body or porous zone added with add_geometry() or add_porous()");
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
          {centre[0], centre[1], centre[2]}, l.nbr, l.links, l.bc_u};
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
  // The drag that the medium of porous zone `id` took from the fluid at the end of the last
  // level-0 step and its moment about `centre`: the cells of every level with their volume
  // (refined_porous_force.hpp), in level-0 units.
  std::array<double, 6> porous_force(CellId id, std::array<double, 3> centre) const {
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
      const ScalarsT sc = scalars_for(L, true, true);  // the force of the stored populations
      const auto ib = ibm_.field(L);
      BlockPorousDrag<S, SS, Real, FView, FlagView, TableView, ScalarsT, std::decay_t<decltype(ib)>,
                      SrcT, WhereView, std::decay_t<decltype(l.nbr)>, B>
          fn{6, l.cur, FView(), l.flags, table_, sc, sc.buoy.f0[0], sc.buoy.f0[1], sc.buoy.f0[2],
             state_viscosity(L), std::ldexp(1.0, -L), ib, sources(L, true), coords, id,
             {centre[0], centre[1], centre[2]}, l.nbr};
      std::array<double, 6> sum{};
      Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> res(
          sum.data(), 6);
      Kokkos::parallel_reduce("lattiflow::refined_porous_force",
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
  std::vector<BodyRecord> body_history(CellId id, bool clear) override {
    return ibm_.history(id, clear);
  }
  int body_level(CellId id) const override { return ibm_.level(id); }

  // ---- scalars and buoyancy ----------------------------------------------------
  int add_scalar(double diffusivity) override {
    return add_scalar(diffusivity, ScalarScheme::Lattice, 0.0);
  }
  int add_scalar(double diffusivity, ScalarScheme scheme, double turbulent_prandtl) override {
    check_turbulent_prandtl(turbulent_prandtl, cfg_.smagorinsky);
    if (!(diffusivity > 0.0))
      throw std::invalid_argument("lattiflow::add_scalar: diffusivity must be > 0");
    if (int(scalars_.size()) >= kMaxScalars)
      throw std::runtime_error("lattiflow::add_scalar: at most " + std::to_string(kMaxScalars) +
                               " scalars are supported");
    const bool fv = scheme != ScalarScheme::Lattice;
    if (fv && reactions_on())
      throw std::logic_error("lattiflow::add_scalar: finite-volume scalars cannot be added next to a "
                             "reaction (set_reaction) yet");
    if (fv) fv_check_diffusivity(diffusivity, "add_scalar");
    scalars_.push_back({diffusivity});
    const int s = int(scalars_.size()) - 1;
    scalars_[s].fv = fv;
    scalars_[s].scheme = scheme;
    scalars_[s].prandtl = turbulent_prandtl;
    if (!levels_.empty()) {
      alloc_scalar(s);
      set_scalar_uniform(0.0, s);
    }
    return s;
  }

  void set_scalar_bounds(int s, double lower, double upper) override {
    if (!info(s, "set_scalar_bounds").fv)
      throw std::invalid_argument("lattiflow::set_scalar_bounds: scalar " + std::to_string(s) +
                                  " needs a finite-volume scheme (ScalarScheme::Weno5, Muscl, ...)");
    fv_check_bounds(lower, upper);
    scalars_[s].lo = lower;
    scalars_[s].hi = upper;
    if (!levels_.empty()) fv_.set_bounds(s, lower, upper);
  }

  int num_scalars() const override { return int(scalars_.size()); }
  double scalar_diffusivity(int s) const override {
    return info(s, "scalar_diffusivity").diffusivity;
  }

  void set_scalar_uniform(double value, int s) override {
    info(s, "set_scalar_uniform");
    require_built("set_scalar_uniform");
    with_reactions(s, [&] {
      for (int L = 0; L < num_levels(); ++L) fill_scalar(L, s, CView(), value);
    });
    if (time_step_ == 0) init_moments();  // the records of the flow hold half of the buoyancy
    if (scalars_[s].fv)
      set_fv_values(s);
    else
      init_scalar_moments(s);
    if (force_reads_flow()) {
      force_known_ = false;
      start_again();
    }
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
    with_reactions(s, [&] {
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
    });
    if (time_step_ == 0) init_moments();  // the records of the flow hold half of the buoyancy
    if (scalars_[s].fv)
      set_fv_values(s);
    else
      init_scalar_moments(s);
    if (force_reads_flow()) {
      force_known_ = false;
      start_again();
    }
  }

  std::vector<double> scalar(int M, int s) const override {
    no_two_fluids("scalar");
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
      const bool stored = kept(s);  // sum_i h_i = C + Q/2 there: the value kept per cell
      const bool fv = scalars_[s].fv;  // sum rho C, what its update keeps
      const FView g = l.cur;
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
            if (fv) {
              double r = 0;
              for (int i = 0; i < S::Q; ++i) r += double(g(p, i, b));
              acc += r * double(c(p, b));
              return;
            }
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
    scalars_[s].field = any ? src.field : ScalarFn();
    scalars_[s].q_formula = Formula();
    for (int a = 0; a < 3; ++a) scalars_[s].g[a] = a < D ? src.velocity[a] : 0.0;
    for (int L = 0; L < num_levels(); ++L)
      levels_[L].sc[s].q =
          any ? to_cells(L, q[L], std::ldexp(1.0, -L), "lattiflow::refined_source") : CView();
    for (int L = 0; L < num_levels(); ++L) shift_source(L, s, before[L], sources(L));
    Kokkos::fence();
  }

  void set_scalar_source_formula(int s, const Formula& source) override {
    if (info(s, "set_scalar_source_formula").fv)
      throw std::logic_error("lattiflow::set_scalar_source_formula: finite-volume scalars "
                             "(ScalarScheme::Weno5, Muscl, ...) do not support a source formula yet");
    require_built("set_scalar_source_formula");
    check_source_formula(source, int(scalars_.size()));
    std::vector<SrcT> before;
    for (int L = 0; L < num_levels(); ++L) {
      before.push_back(sources(L));
      if (!before[L].scalar.on[s]) store_scalar_values(L);
    }
    scalars_[s].q_formula = source;
    scalars_[s].field = ScalarFn();
    for (int L = 0; L < num_levels(); ++L)
      levels_[L].sc[s].q =
          source.op.empty() ? CView() : CView("lattiflow::refined_source", Shape::cells, levels_[L].nblocks);
    for (int L = 0; L < num_levels(); ++L) {
      fill_sources(L, double(time_step_));
      shift_source(L, s, before[L], sources(L));
    }
    Kokkos::fence();
  }

  void set_reaction(int s, const Formula& reaction) override {
    info(s, "set_reaction");
    require_built("set_reaction");
    if (any_fv())
      throw std::logic_error("lattiflow::set_reaction: finite-volume scalars (ScalarScheme::Weno5, Muscl, "
                             "...) do not support reactions yet, nor does a lattice scalar next to one");
    check_reaction(reaction, scalars_, s);
    for (int L = 0; L < num_levels(); ++L) store_scalar_values(L);  // the values that the formula reads
    with_reactions(kNoScalar, [&] { scalars_[s].reaction = reaction; });
    Kokkos::fence();
  }

  void set_viscosity(const Formula& nu, double lowest, double highest) override {
    require_built("set_viscosity");
    if (nu.op.empty()) {
      viscosity_formula_ = Formula();
      for (Level& l : levels_) {
        l.rate = l.shear = CView();
        resize_records(l);
      }
      return;
    }
    check_viscosity_formula(nu, lowest, highest, int(scalars_.size()));
    check_viscosity_support("set_viscosity");
    for (int L = 0; L < num_levels(); ++L) store_scalar_values(L);  // the values that the formula reads
    const bool first = !has_viscosity(), shear = formula_has(nu, Formula::ShearRate, Formula::ShearRate);
    viscosity_formula_ = nu;
    nu_lowest_ = lowest;
    nu_highest_ = highest;
    nu_fixed_ = formula_is_fixed(nu);
    if (shear && levels_[0].shear.data() == nullptr) shear_known_ = false;
    for (int L = 0; L < num_levels(); ++L) {
      Level& l = levels_[L];
      if (first) {  // the records are those of a step with one viscosity
        l.rate = CView("lattiflow::viscosity_rate", Shape::cells, l.nblocks);
        Kokkos::deep_copy(l.rate, Real(1.0 / (3.0 * state_viscosity(L) + 0.5)));
        resize_records(l);
        store_viscosity(L, l.mom_new);
        store_viscosity(L, l.mom_old);
      }
      if (!shear)
        l.shear = CView();
      else if (l.shear.data() == nullptr)
        l.shear = CView("lattiflow::shear_rate", Shape::cells, l.nblocks);
      if (nu_fixed_) update_viscosity(L, l.rate);
    }
    Kokkos::fence();
  }
  std::vector<double> viscosity_field(int M) const override { return sample(M, kViscosity); }
  long long viscosity_limited() const override {
    long long n = 0;
    for (int L = 0; has_viscosity() && L < num_levels(); ++L) {
      long long here = 0;
      know_shear();
      Kokkos::parallel_reduce("lattiflow::viscosity_limited", Policy(0, index_t(Shape::interior) * levels_[L].nblocks),
                              viscosity_fill(L, CView()), here);
      n += here;
    }
    return n;
  }

  void set_buoyancy_field(int s, const VectorFn& b, double reference) override {
    if (info(s, "set_buoyancy_field").fv && b) no_fv_force("set_buoyancy_field");
    require_built("set_buoyancy_field");
    no_two_fluids("set_buoyancy_field");
    const auto v = vector_cells(b, "set_buoyancy_field: the buoyancy");
    change_force([&] {
      scalars_[s].buoyancy = b;
      scalars_[s].buoyancy_reference = reference;
      for (int L = 0; L < num_levels(); ++L)
        for (int a = 0; a < D; ++a)
          levels_[L].sc[s].b[a] = b ? to_cells(L, v[L], 1.0, "lattiflow::refined_buoyancy", a, 3) : CView();
    });
  }

  // Brinkman drag -alpha rho u: the force of a sponge layer with target velocity
  // zero that relaxes no scalar, so it is stored as one (Level::sponge).
  void set_brinkman(const ScalarFn& alpha) override {
    require_built("set_brinkman");
    if (!alpha) throw std::invalid_argument("lattiflow::set_brinkman: empty function");
    if (sponge_on() && !brinkman_)
      throw std::logic_error("lattiflow::set_brinkman: a Brinkman field cannot be combined with a "
                             "sponge layer (set_sponge)");
    const std::vector<std::vector<double>> a = eval_cells(alpha);
    for (const auto& l : a)
      for (double v : l)
        if (!(v >= 0.0) || !std::isfinite(v))
          throw std::invalid_argument("lattiflow::set_brinkman: alpha must be finite and >= 0");
    brinkman_ = any_nonzero(a);
    sponge_fn_ = {};
    if (brinkman_) sponge_fn_.rate = alpha;
    for (int L = 0; L < num_levels(); ++L) {
      levels_[L].sponge = {};
      if (brinkman_)
        levels_[L].sponge.sig =
            to_cells(L, a[L], std::ldexp(1.0, -L), "lattiflow::refined_brinkman");
    }
    for (double& u : sponge_u_) u = 0.0;
    for (int a = 0; a < 6; ++a) sponge_w_[a] = a < 3 ? 1.0 : 0.0;
    Kokkos::fence();
  }

  std::vector<double> brinkman(int M) const override {
    require_built("brinkman");
    const auto n = grid(M);
    std::vector<double> out(std::size_t(n[0]) * n[1] * n[2], 0.0);
    for (int L = 0; brinkman_ && L < num_levels(); ++L) {
      const auto sig =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), levels_[L].sponge.sig);
      for_each_sample(L, M, [&](int b, int r, std::size_t o, double wgt) {
        int x, y, z;
        Shape::coords(r, x, y, z);
        out[o] += wgt * std::ldexp(double(sig(Shape::index(x, y, z), b)), L);
      });
    }
    return out;
  }

  void set_sponge(const RefinedSponge& sp) override {
    require_built("set_sponge");
    if (brinkman_)
      throw std::logic_error("lattiflow::set_sponge: a sponge layer cannot be combined with a "
                             "Brinkman field (set_brinkman)");
    const int ns = int(scalars_.size());
    for (double w : sp.directions)
      if (!(w >= 0.0 && w <= 1.0))
        throw std::invalid_argument("lattiflow::set_sponge: directions are factors of the rate, "
                                    "each from 0 to 1 (got " + std::to_string(w) + ")");
    for (double w : sp.rotation)
      if (!(w >= -1.0 && w <= 1.0))
        throw std::invalid_argument("lattiflow::set_sponge: the rotation is a factor of the rate, "
                                    "each component from -1 to 1 (got " + std::to_string(w) + ")");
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
    if (any && rotation_on() && !plain_sponge(sp.directions, sp.rotation))
      throw std::logic_error("lattiflow::set_sponge: with a rotation that differs from plane to "
                             "plane (set_rotation_profile) the sponge needs the same rate in "
                             "every direction and no rotation of its own");
    sponge_fn_ = any ? sp : RefinedSponge();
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
    sponge_max_.assign(num_levels(), 0.0);
    for (int L = 0; any && L < num_levels(); ++L)
      for (double r : rate[L]) sponge_max_[L] = std::max(sponge_max_[L], std::ldexp(r, -L));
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
    for (int a = 0; a < 3; ++a) {
      sponge_u_[a] = a < D ? sp.velocity[a] : 0.0;
      sponge_w_[a] = a < D ? sp.directions[a] : 1.0;
      sponge_w_[3 + a] = D == 3 || a == 2 ? sp.rotation[a] : 0.0;  // 2D: about z
    }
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
    update_rotation_target();
    Kokkos::fence();
  }

  static bool plain_sponge(const std::array<double, 3>& d, const std::array<double, 3>& r) {
    return d[0] == 1.0 && d[1] == 1.0 && d[2] == 1.0 && r[0] == 0.0 && r[1] == 0.0 && r[2] == 0.0;
  }

  void set_rotation_profile(const VectorFn& f) override {
    require_built("set_rotation_profile");
    if (!f) {
      rotation_fn_ = VectorFn();
      for (Level& l : levels_)
        for (auto& v : l.sponge.rot) v = CView();
      update_rotation_target();
      return;
    }
    if (D != 3)
      throw std::invalid_argument("lattiflow::set_rotation_profile: a rotation that differs from "
                                  "plane to plane of the z axis needs a 3D solver");
    if (sponge_on() && !plain_sponge({sponge_w_[0], sponge_w_[1], sponge_w_[2]},
                                     {sponge_w_[3], sponge_w_[4], sponge_w_[5]}))
      throw std::logic_error("lattiflow::set_rotation_profile: cannot be combined with a sponge "
                             "whose rate differs between the directions or that has a rotation "
                             "of its own (a drag, a uniform rotation)");
    // Per padded cell of every level: the rate of its plane, the largest component (as the
    // regular solver), and the direction.
    std::vector<std::vector<double>> q(num_levels());
    for (int L = 0; L < num_levels(); ++L) {
      std::vector<double> x, y, z;
      cell_centres(L, x, y, z);
      std::vector<double> v(3 * x.size(), 0.0);
      f(x.size(), x.data(), y.data(), z.data(), v.data());
      q[L].assign(4 * x.size(), 0.0);
      for (std::size_t i = 0; i < x.size(); ++i) {
        const double* c = v.data() + 3 * i;
        for (int k = 0; k < 3; ++k)
          if (!(c[k] > -2.0 && c[k] < 2.0))
            throw std::invalid_argument(
                "lattiflow::set_rotation_profile: each component of the Coriolis parameter must "
                "be below 2 in size, per level-0 time step (got " + std::to_string(c[k]) + ")");
        rotation_parts(c, q[L].data() + 4 * i);
      }
    }
    rotation_fn_ = f;  // for the blocks that adaptive refinement makes (refined_rebuild.hpp)
    // New views: the state of the outputs keeps the old ones until the next step.
    for (int L = 0; L < num_levels(); ++L)
      for (int k = 0; k < 4; ++k)
        levels_[L].sponge.rot[k] = to_cells(L, q[L], k == 0 ? std::ldexp(1.0, -L) : 1.0,
                                            "lattiflow::refined_rotation", k, 4);
    update_rotation_target();
    Kokkos::fence();
  }

  // The target of the sponge with a rotation per plane: with the rate s and the target ut of
  // the sponge and the rotation Omega of the cell (both of the level: the result does not
  // depend on the level),
  //   ut' = (s^2 ut + (Omega . ut) Omega - s Omega x ut) / (s^2 + |Omega|^2)
  // where s > 0, and 0 elsewhere (Solver::update_rotation_target). New views; left empty when
  // the target is zero everywhere.
  // The rate of a vector (c[0..2]), its largest component, and its direction: q[0], q[1..3].
  static void rotation_parts(const double* c, double* q) {
    q[0] = std::max({std::abs(c[0]), std::abs(c[1]), std::abs(c[2])});
    for (int k = 0; k < 3; ++k) q[1 + k] = q[0] > 0.0 ? c[k] / q[0] : 0.0;
  }
  void update_rotation_target() {
    for (Level& l : levels_) rotation_target(l);
  }
  void rotation_target(Level& l) {
    {
      for (auto& v : l.sponge.rut) v = CView();
      if (l.sponge.rot[0].data() == nullptr || l.sponge.sig.data() == nullptr) return;
      const bool field = l.sponge.utf[0].data() != nullptr;
      if (!field && sponge_u_[0] == 0.0 && sponge_u_[1] == 0.0 && sponge_u_[2] == 0.0) return;
      const int nb = int(l.sponge.sig.extent(1));  // also of a level that is being made (rebuild)
      for (auto& v : l.sponge.rut) v = CView("lattiflow::refined_sponge_u", Shape::cells, nb);
      const CView sig = l.sponge.sig, u0 = l.sponge.utf[0], u1 = l.sponge.utf[1],
                  u2 = l.sponge.utf[2];
      const CView o0 = l.sponge.rut[0], o1 = l.sponge.rut[1], o2 = l.sponge.rut[2];
      const CView r0 = l.sponge.rot[0], r1 = l.sponge.rot[1], r2 = l.sponge.rot[2],
                  r3 = l.sponge.rot[3];
      const double c0 = sponge_u_[0], c1 = sponge_u_[1], c2 = sponge_u_[2];
      Kokkos::parallel_for(
          "lattiflow::refined_rotation_target", Policy(0, index_t(Shape::cells) * nb),
          KOKKOS_LAMBDA(const index_t idx) {
            const int b = idx / Shape::cells, p = idx - b * Shape::cells;
            const double s = double(sig(p, b));
            if (!(s > 0.0)) return;
            const double t[3] = {field ? double(u0(p, b)) : c0, field ? double(u1(p, b)) : c1,
                                 field ? double(u2(p, b)) : c2};
            const double r = double(r0(p, b));
            const double w[3] = {r * double(r1(p, b)), r * double(r2(p, b)), r * double(r3(p, b))};
            const double wt = w[0] * t[0] + w[1] * t[1] + w[2] * t[2];
            const double inv = 1.0 / (s * s + w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
            o0(p, b) = Real(inv * (s * s * t[0] + wt * w[0] - s * (w[1] * t[2] - w[2] * t[1])));
            o1(p, b) = Real(inv * (s * s * t[1] + wt * w[1] - s * (w[2] * t[0] - w[0] * t[2])));
            o2(p, b) = Real(inv * (s * s * t[2] + wt * w[2] - s * (w[0] * t[1] - w[1] * t[0])));
          });
    }
  }

  // ---- time stepping -----------------------------------------------------
  void run(int steps) override {
    require_built("run");
    if (steps < 0) throw std::invalid_argument("lattiflow::run: steps must be >= 0");
    Kokkos::fence();
    updates_ = 0.0;
    const FlushDenormals flush;
    const SteadyTimer timer;
    advance_sampled(steps);
    Kokkos::fence();
    finish_run(steps, timer.seconds());
  }

  long long time_step() const override { return time_step_; }

  // ---- checkpoint and restart (checkpoint.hpp, docs/algorithms/checkpoint.md) --
  // Arrays in the order of the views (the same on every device).
  void check_checkpoint() const override {
    require_built("save_checkpoint");
    no_two_fluids("save_checkpoint");
    if (ibm_.any_porous())
      throw std::logic_error("lattiflow::RefinedSolver::save_checkpoint: a porous shape that moves "
                             "is not written to a checkpoint yet; run without a break, or keep the "
                             "shape at rest (no velocity, angular_velocity or spring)");
  }

  void save_checkpoint(const std::string& path) const override {
    check_checkpoint();
    Kokkos::fence();
    CheckpointWriter w(path);
    checkpoint_header(w, "refined", lattice_name(D, S::Q), cfg_.nx, cfg_.ny, cfg_.nz,
                      precision_name(sizeof(Real)), 1);
    w.header("block size", B);
    if (follow_.rule.every > 0) {
      save_blocks(w);
    } else {
      w.header("levels", static_cast<long long>(levels_.size()));
      for (std::size_t L = 0; L < levels_.size(); ++L)
        w.header("blocks of level " + std::to_string(L), levels_[L].nblocks);
    }
    w.header("scalars", static_cast<long long>(scalars_.size()));
    if (any_fv()) w.header("scalar schemes", fv_schemes());
    if (has_viscosity()) w.header("viscosity", "formula");
    if (has_force_formula()) w.header("body force", "formula");
    w.header("immersed bodies", ibm_.summary());
    w.value(std::int64_t(time_step_));
    w.value(state_force_);  // the force of the last step
    for (const Level& l : levels_) {
      w.array(l.coords.data(), l.coords.size());
      write_view(w, l.cur, false);
      write_view(w, l.old, false);
      const MView records[2] = {l.mom_old, l.mom_new};
      for (const MView& m : records) {
        const FileRecords h("lattiflow::checkpoint", m.extent(0), m.extent(1));
        Kokkos::deep_copy(h, m);
        write_view(w, h, false);
      }
      for (const auto& sc : l.sc) {
        write_view(w, sc.h, false);
        write_view(w, sc.h_old, false);
        write_view(w, sc.c, false);
      }
      if (has_viscosity()) write_view(w, l.rate, false), write_view(w, l.shear, false);
    }
    if (has_force_formula())
      for (const Level& l : levels_)
        for (int a = 0; a < D; ++a) {
          write_view(w, (any_fv() ? l.given : l.force).f[a], false);
          write_view(w, l.prev.f[a], false);
          write_view(w, l.prev2.f[a], false);
        }
    if (any_fv()) {
      w.value(fv_force_b_);
      fv_.each_state([&](const auto& v) { write_view(w, v, false); });
      for (const auto& l : fv_.levels) {
        w.value(l.history());
        w.value(l.t_now);
        w.value(l.t_old);
        w.value(l.t_last);
      }
      for (const Level& l : levels_)
        for (int a = 0; a < D && fv_force_b_.any; ++a) write_view(w, l.force.f[a], false);
    }
    ibm_.save(w);
    checkpoint_viscosity(w, (tau(0) - 0.5) / 3.0);
    w.close();
  }

  void load_checkpoint(const std::string& path) override {
    require_built("load_checkpoint");
    no_two_fluids("load_checkpoint");
    restart_ = nullptr;
    CheckpointReader r(path);
    check_header(r, "refined", lattice_name(D, S::Q), cfg_.nx, cfg_.ny, cfg_.nz,
                 precision_name(sizeof(Real)), 1);
    r.expect("block size", B);
    if (follow_.rule.every > 0) {
      load_blocks(r);
    } else {
      r.expect("levels", static_cast<long long>(levels_.size()));
      for (std::size_t L = 0; L < levels_.size(); ++L)
        r.expect("blocks of level " + std::to_string(L), levels_[L].nblocks);
    }
    r.expect("scalars", static_cast<long long>(scalars_.size()));
    if (any_fv()) r.expect("scalar schemes", fv_schemes());
    if (has_viscosity()) r.expect("viscosity", "formula");
    if (has_force_formula()) r.expect("body force", "formula");
    r.expect("immersed bodies", ibm_.summary());
    time_step_ = r.value<std::int64_t>();
    mark_state();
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
      const MView records[2] = {l.mom_old, l.mom_new};
      for (const MView& m : records) {
        const FileRecords h("lattiflow::checkpoint", m.extent(0), m.extent(1));
        read_view(r, h, "level coupling", false);
        Kokkos::deep_copy(m, h);
      }
      for (auto& sc : l.sc) {
        read_view(r, sc.h, "scalar populations", false);
        read_view(r, sc.h_old, "scalar populations", false);
        read_view(r, sc.c, "scalar values", false);
      }
      if (has_viscosity()) read_view(r, l.rate, "viscosity", false), read_view(r, l.shear, "shear rate", false);
    }
    if (has_force_formula())
      for (Level& l : levels_)
        for (int a = 0; a < D; ++a) {
          read_view(r, given_force(l).f[a], "body force", false);
          read_view(r, l.prev.f[a], "body force", false);
          read_view(r, l.prev2.f[a], "body force", false);
        }
    force_known_ = shear_known_ = true;
    if (any_fv()) {
      update_fv_force(false);  // the arrays of the force
      const FvBuoyancy saved = r.value<FvBuoyancy>();
      fv_.each_state([&](const auto& v) { read_view(r, v, "finite-volume scalars", false); });
      for (auto& l : fv_.levels) {
        l.set_history(r.value<std::int64_t>());
        l.t_now = r.value<double>();
        l.t_old = r.value<double>();
        l.t_last = r.value<double>();
      }
      std::vector<typename Level::ForceField> last;  // the force of the last step
      for (const Level& l : levels_) {
        last.push_back(l.given);
        for (int a = 0; a < D && saved.any; ++a) {
          last.back().f[a] = CView("lattiflow::refined_fv_force", Shape::cells, l.nblocks);
          read_view(r, last.back().f[a], "force of the finite-volume scalars", false);
        }
      }
      const bool same = saved == fv_force_b_;
      if (!same)  // another buoyancy is set now: its force from the values of the file
        for (int s = 0; s < int(scalars_.size()); ++s)
          if (scalars_[s].fv) fv_.refresh(s, scalars_[s].diffusivity, table_);
      for (int L = 0; L < num_levels(); ++L) {
        if (same)
          levels_[L].force = last[L];
        else if (fv_force_b_.any)
          fv_force(L, levels_[L].force, levels_[L].given, fv_force_b_, 0.0);
      }
      sync_sponge_state();
      if (!same) {
        fv_state_b_ = saved;
        for (int L = 0; L < num_levels(); ++L) levels_[L].force_state = last[L];
      }
    }
    ibm_.load(r);
    if (!any_fv()) sync_sponge_state();  // not in the file: the sponge set now (as Solver)
    for (int L = 0; L < num_levels(); ++L) fill_sources(L, double(time_step_));
    reset_averaging();    // not in the file: sums of another history
    Kokkos::fence();
  }

  // ---- zero-copy views and probes ------------------------------------------
  DeviceArray device_populations(int level, int field) override {
    const Level& l = levels_[built_level(level, "device_populations")];
    if (field >= 0) no_populations(field, "device_populations");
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
    no_two_fluids("device_scalar");
    info(s, "device_scalar");
    return device_values(level, 2 + s, "device_scalar");
  }

  std::vector<double> probe(const std::vector<std::array<int, 3>>& cells,
                            int level) const override {
    no_two_fluids("probe");
    const auto where = locate(cells, level, "probe");
    ProbeView out("lattiflow::probes", 1, cells.size(), probe_values());
    record_probes(where, out, 0);
    return to_host(out);
  }

  std::vector<double> run_probes(int steps, const std::vector<std::array<int, 3>>& cells,
                                 int level, int every) override {
    require_built("run_probes");
    no_two_fluids("run_probes");
    if (steps < 0) throw std::invalid_argument("lattiflow::run_probes: steps must be >= 0");
    if (every < 1) throw std::invalid_argument("lattiflow::run_probes: every must be >= 1");
    auto where = locate(cells, level, "run_probes");
    const int samples = steps / every;
    ProbeView out("lattiflow::probe_series", samples, cells.size(), probe_values());
    Kokkos::fence();
    updates_ = 0.0;
    const SteadyTimer timer;
    for (int k = 0; k < samples; ++k) {
      const long long blocks = follow_.report.changes;
      advance_sampled(every);
      if (follow_.report.changes != blocks) where = locate(cells, level, "run_probes");
      record_probes(where, out, k);
    }
    advance_sampled(steps - samples * every);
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
    if (two_.on) {
      double cells = 0;
      for (int L = 0; L < num_levels(); ++L) cells += std::ldexp(double(levels_[L].fluid), -D * L);
      const double light = light_fluid();
      return two_.fluids.rho_light * light + two_.fluids.rho_heavy * (cells - light);
    }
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

  // ---- post-processing (refined_post.hpp, docs/algorithms/refined_output.md) ----
  FieldData derived(const std::string& quantity, int M, const FieldRef& field,
                    const PostOptions& o) const override {
    if (quantity == "dissipation" || quantity == "wall_shear_stress") no_two_fluids(quantity);
    const LevelPost<Exec> p = level_post(M, "derived");
    return p.field_data(p.derived_post(quantity, field, o));
  }
  std::vector<double> reduce(const std::string& op, int M, const FieldRef& field,
                             const ReduceOptions& o) const override {
    return level_post(M, "reduce").reduce_field(op, field, o);
  }
  Nusselt nusselt(int M, int s, int axis, double delta, double height) const override {
    check_nusselt(info(s, "nusselt").prandtl);
    return level_post(M, "nusselt").nusselt_of(s, axis, delta, height);
  }
  std::array<double, 3> gravity() const override { return gravity_; }
  std::array<double, 2> buoyancy(int s) const override {
    const ScalarInfo& sc = info(s, "buoyancy");
    return {sc.expansion, sc.reference};
  }

  // ---- time averages: sums per cell of every level ------------------------------
  void start_averaging(const std::vector<std::string>& fields, int every, bool products) override {
    require_built("start_averaging");
    no_two_fluids("start_averaging");
    if (fields.empty()) throw std::invalid_argument("lattiflow::start_averaging: no fields");
    if (every < 1) throw std::invalid_argument("lattiflow::start_averaging: every must be >= 1");
    const bool same = !avg_.levels.empty() && fields == avg_.fields && every == avg_.every &&
                      products == avg_.products;
    if (!same) {
      Averaging a;
      a.fields = fields;
      a.every = every;
      a.products = products;
      for (const std::string& f : fields) {
        const int what = f == "pressure" ? 0 : field_index(f);
        if (what < 0)
          throw std::invalid_argument("lattiflow::start_averaging: cannot average '" + f +
                                      "' on a refined grid (velocity, density, pressure, "
                                      "scalar:<s>); take a derived field of the average instead");
        a.offset.push_back(a.nk);
        a.nk += what == 1 ? D : 1;
      }
      for (const Level& l : levels_) {
        const auto sums = [&](const char* label, int nk) {
          return AvgView(label, nk, l.nblocks, Shape::interior, 1);
        };
        a.levels.push_back({sums("lattiflow::avg_work", a.nk), sums("lattiflow::avg_shift", a.nk),
                            sums("lattiflow::avg_sum1", a.nk),
                            sums("lattiflow::avg_sum2", products ? a.nk * (a.nk + 1) / 2 : 0)});
      }
      avg_ = std::move(a);
    }
    avg_.on = true;
  }
  void stop_averaging() override { avg_.on = false; }
  void reset_averaging() override {
    for (const auto& l : avg_.levels) {
      Kokkos::deep_copy(l.sum1, 0.0);
      Kokkos::deep_copy(l.sum2, 0.0);
    }
    avg_.samples = 0;
    avg_.phase = 0;
  }
  long long averaging_samples() const override { return avg_.samples; }
  FieldData time_covariance(const std::string& a, const std::string& b, int M) const override {
    require_built("time_covariance");
    HostField f = covariance(M, grid_ids(M), a, b);
    const auto n = grid(M);
    FieldData out;
    out.values = std::move(f.values);
    out.shape = f.comp;
    out.shape.insert(out.shape.end(), {n[0], n[1], n[2]});
    return out;
  }

  double last_run_seconds() const override { return last_seconds_; }
  double last_mlups() const override { return last_mlups_; }

 public:  // CUDA: types in the signature of a function with a kernel must be public
  struct Level {
    int nblocks = 0;
    std::vector<std::array<int, 3>> coords;  // block coordinates at this level
    FView cur, old;                          // populations at t and (after a step) t - dt
    FlagView flags;
    FlagView inner_ids;  // flags, the cells beside a boundary marked as boundary cells
    IndexList near_cells;  // the list of these cells (step_cells() in step_cells.hpp)
    HaloView halo;  // halo cells fed by another level (same-level ones are read in place)
    NbrView nbr;    // same-level neighbour block per direction (3^dim), or -1
    // Cells whose moments feed the halo of another level, and their moments
    // at the previous and the current time of this level.
    CellList mom_cells;
    MView mom_old, mom_new;
    IndexList row_first;   // on a CPU: the records by rows of cells (RowRecords in refined_rows.hpp)
    CellList row_records;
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
      CView b[3];      // set_buoyancy_field, level-0 values, or empty
    };
    std::vector<Scalar> sc;
    // Sponge layer (set_sponge): rate of this level per padded cell (the
    // level-0 rate times 2^-L; empty: none) and the target velocity profile
    // (or empty: uniform). state: the sponge that goes with the stored
    // populations (the one of the last step), for the outputs.
    struct SpongeFields {
      CView sig, utf[3];
      // Rotation per plane of z (set_rotation_profile; empty: none): the rate of this level
      // and the direction, as BlockSources::rot; rut: the target of the sponge with it, the
      // velocity at which the two forces cancel (empty: zero).
      CView rot[4], rut[3];
    };
    SpongeFields sponge, sponge_state;
    // Given force per padded cell (set_body_force_field) in units of this
    // level (the level-0 force times 2^-L), or empty; state: as for the sponge.
    struct ForceField {
      CView f[3];
    };
    ForceField force, force_state;
    // With finite-volume scalars `force` holds their buoyancy too; the given
    // force alone: set now, contained in `force`, and that of the last step.
    ForceField given, force_given, given_state;
    // With a formula (refined_formula.hpp) the given force is that of the formula and the buoyancy
    // fields too. base: set_body_force_field alone; prev, prev2: the values of the last step and of the
    // one before without it, when they read the flow.
    ForceField base, prev, prev2;
    mutable WhereView where;  // coords on the device, made by places()
    // set_viscosity: the relaxation rate of each cell in the last collision, and its shear rate per step of
    // the level (empty: the formula does not read it).
    CView rate, shear;
    // Two fluids: the populations h of the phase and phi = sum_i h_i on the finest level, and the
    // fluid of every block (0 light, 1 heavy) on the others.
    struct Phase {
      FView h, h_old;
      CView phi;
      BlockInts fluid;
      std::vector<int> of;  // the same on the host
    } phase;
  };

 private:
  struct ScalarInfo {
    double diffusivity = 0.0;
    double prandtl = 0.0;  // turbulent Prandtl number, 0: no eddy diffusivity (eddy_diffusivity.hpp)
    double expansion = 0.0, reference = 0.0;
    // Source term (set_scalar_source) and sponge target (set_sponge), level-0 values.
    double rate = 0.0, g[3] = {0.0, 0.0, 0.0};
    ScalarFn field;       // its part per cell as given, for the cells of new blocks (refined_rebuild.hpp)
    bool relax = false;   // relaxed by the sponge
    double target = 0.0;  // towards this value (or the level's profile tf)
    Formula q_formula;    // set_scalar_source_formula, or empty
    Formula reaction;     // set_reaction, or empty
    VectorFn buoyancy;    // set_buoyancy_field, or empty
    double buoyancy_reference = 0.0;
    bool fv = false;      // a finite-volume scheme (refined_weno.hpp)
    ScalarScheme scheme = ScalarScheme::Lattice;
    double lo = -std::numeric_limits<double>::infinity(), hi = -lo;  // set_scalar_bounds()
    bool bounded() const { return fv_bounded(scheme, lo, hi); }
  };

  // ---- scalar source terms and sponge layers (helpers) -------------------------
  using SrcT = BlockSources<Real, CView>;
  bool force_field_on() const {
    return on_any_level([](const Level& l) { return l.force.f[0].data() != nullptr; });
  }
  bool sponge_on() const {
    return on_any_level([](const Level& l) { return l.sponge.sig.data() != nullptr; });
  }
  // A level without blocks (a box over the whole domain) may have empty views.
  template <class Test>
  bool on_any_level(const Test& test) const {
    return std::any_of(levels_.begin(), levels_.end(), test);
  }
  // Scalar s has a source term or is relaxed by the sponge: its populations
  // hold sum_i h_i = C + Q/2, its value is Level::Scalar::c.
  bool source_on(int s) const {
    const ScalarInfo& sc = scalars_[s];
    return sc.rate != 0.0 || sc.g[0] != 0.0 || sc.g[1] != 0.0 || sc.g[2] != 0.0 ||
           on_any_level([s](const Level& l) {  // no scalars yet during build()
             return s < int(l.sc.size()) && l.sc[s].q.data() != nullptr;
           }) ||
           (sponge_on() && sc.relax) || sc.buoyancy || in_reaction(scalars_, s) ||
           std::any_of(force_formula_.begin(), force_formula_.end(),
                       [s](const Formula& f) { return formula_names(f, s); });
  }
  // The value of scalar s is kept in Level::Scalar::c.
  bool kept(int s) const { return scalars_[s].fv || source_on(s); }
  // A force on the fluid: the body force, immersed bodies (IBM) or the drag of a porous zone.
  bool any_force() const {
    return force_[0] != 0.0 || force_[1] != 0.0 || force_[2] != 0.0 || ibm_.active() ||
           next_porous_ > kFirstPorousId;
  }
  bool sources_on() const {
    if (sponge_on() || force_field_on()) return true;
    for (int s = 0; s < int(scalars_.size()); ++s)
      if (!scalars_[s].fv && source_on(s)) return true;
    return false;
  }
  // A free-slip boundary has a stress (Boundary::stress).
  bool any_stress() const {
    for (int id = 1; id < next_id_; ++id)
      if (table_host_(id).sx != Real(0) || table_host_(id).sy != Real(0) ||
          table_host_(id).sz != Real(0))
        return true;
    return false;
  }
  // A rotation that differs from plane to plane of z is set (set_rotation_profile).
  bool rotation_on() const {
    return on_any_level([](const Level& l) { return l.sponge.rot[0].data() != nullptr; });
  }
  // The kernels of an ocean surface layer are needed (BlockSources with Planes): those of the
  // sources, with the stress of a free-slip face and the rotation per plane.
  using SrcPlanesT = BlockSources<Real, CView, true>;
  bool planes_on() const { return any_stress() || rotation_on(); }
  SrcPlanesT plane_sources(int L, bool output = false) const {
    const SrcT s = sources(L, output);
    SrcPlanesT t;
    t.sponge = s.sponge;
    t.scalar = s.scalar;
    for (int k = 0; k < 4; ++k) t.rot[k] = s.rot[k];
    for (int k = 0; k < kMaxScalars; ++k) t.keep[k] = s.keep[k];
    return t;
  }

  // The kernels with the reactions of the scalars (set_reaction). They have all terms, so a run with a
  // viscosity per cell takes them too.

 public:  // named in the kernel units (refined_advance.cpp.in)
  using ViscosityT = ViscosityModel<Real, BlockField<CView>>;
  bool all_terms() const { return reactions_on() || has_viscosity(); }
  using ReactionsT = BlockReactions<Real, CView, BlockPlaces<D, B, WhereView>>;
  using SrcReactT = BlockSources<Real, CView, true, ReactionsT>;

 private:
  bool reactions_on() const {
    return std::any_of(scalars_.begin(), scalars_.end(), [](const ScalarInfo& s) { return !s.reaction.op.empty(); });
  }
  SrcReactT reaction_sources(int L, bool output = false) const {
    const SrcPlanesT s = plane_sources(L, output);
    SrcReactT t;
    t.sponge = s.sponge;
    t.scalar = s.scalar;
    for (int k = 0; k < 4; ++k) t.rot[k] = s.rot[k];
    for (int k = 0; k < kMaxScalars; ++k) t.keep[k] = s.keep[k];
    t.react = {pack_reactions<Real>(scalars_), places(L), levels_[L].rate};
    return t;
  }
  // Calls fn with the sources of level L in the type of the kernels that this run needs.
  template <class Fn>
  void with_sources(int L, const Fn& fn) const {
    if (all_terms())
      fn(reaction_sources(L));
    else if (planes_on())
      fn(plane_sources(L));
    else if (sources_on())
      fn(sources(L));
    else
      fn(NoBlockSources{});
  }

  // The force per cell, the sponge and the scalar sources of level L as the
  // kernels see them: times 2^-L. `output`: with the force and the sponge that
  // go with the stored populations (force_state, sponge_state) instead of those
  // set now.
  SrcT sources(int L, bool output = false) const {
    SrcT t;
    const Level& l = levels_[L];
    const double scale = std::ldexp(1.0, -L);
    const auto& sp = output ? l.sponge_state : l.sponge;
    t.sponge.sponge = sp.sig.data() != nullptr;
    t.sponge.sig = {sp.sig};
    for (int a = 0; a < 6; ++a)
      t.sponge.w[a] = Real(output ? sponge_w_state_[a] : sponge_w_[a]);
    for (int a = 0; a < 3; ++a) {
      t.sponge.ut[a] = Real(output ? sponge_u_state_[a] : sponge_u_[a]);
      t.sponge.utf[a] = {sp.utf[a]};
      t.sponge.ff[a] = {(output ? l.force_state : l.force).f[a]};
    }
    if (sp.rot[0].data() != nullptr) {
      for (int k = 0; k < 4; ++k) t.rot[k] = sp.rot[k];
      for (int a = 0; a < 3; ++a) {
        t.sponge.ut[a] = Real(0);
        t.sponge.utf[a] = {sp.rut[a]};
      }
    }
    for (int s = 0; s < int(l.sc.size()); ++s) {
      const ScalarInfo& sc = scalars_[s];
      t.scalar.on[s] = kept(s);
      t.scalar.rate[s] = Real(sc.rate * scale);
      for (int a = 0; a < 3; ++a) t.scalar.g[s][a] = Real(sc.g[a] * scale);
      t.scalar.q[s] = {l.sc[s].q};
      t.scalar.relax[s] = sponge_on() && sc.relax;
      t.scalar.target[s] = Real(sc.target);
      t.scalar.tf[s] = {l.sc[s].tf};
    }
    t.scalar.sig = {l.sponge.sig};
    if (force_reads_flow())
      for (int s = 0; s < int(l.sc.size()); ++s) t.keep[s] = l.sc[s].c;
    return t;
  }

  // The sponge and the force per cell of the stored populations are those set
  // now (after a reset, a step or load_checkpoint).
  void sync_sponge_state() {
    for (Level& l : levels_) {
      l.sponge_state = l.sponge;
      l.force_state = l.force;
      l.given_state = l.force_given;
    }
    fv_state_b_ = fv_force_b_;
    force_fn_state_ = force_fn_;
    formula_state_ = has_force_formula();
    for (int a = 0; a < 3; ++a) sponge_u_state_[a] = sponge_u_[a];
    for (int a = 0; a < 6; ++a) sponge_w_state_[a] = sponge_w_[a];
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
  // The same for a function with 3 values per point; they must be finite.
  std::vector<std::vector<double>> vector_cells(const VectorFn& fn, const char* what) const {
    std::vector<std::vector<double>> f(fn ? num_levels() : 0);
    for (int L = 0; L < int(f.size()); ++L) {
      std::vector<double> x, y, z;
      cell_centres(L, x, y, z);
      f[L].assign(3 * x.size(), 0.0);
      fn(x.size(), x.data(), y.data(), z.data(), f[L].data());
      for (double v : f[L])
        if (!std::isfinite(v))
          throw std::invalid_argument(std::string("lattiflow::") + what + " must be finite");
    }
    return f;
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

  // ---- formulas (refined_formula.hpp) -------------------------------------------
  using Places = BlockPlaces<D, B, WhereView>;
  Places places(int L) const { return places(levels_[L], L); }
  Places places(const Level& l, int L) const {
    if (l.where.extent(0) != l.coords.size()) {
      l.where = WhereView("lattiflow::block_places", l.nblocks);
      Kokkos::deep_copy(l.where, Kokkos::View<const int* [3], Kokkos::LayoutRight, Kokkos::HostSpace,
                                              Kokkos::MemoryTraits<Kokkos::Unmanaged>>(l.coords[0].data(),
                                                                                       l.nblocks));
    }
    Places p{l.where, {}, std::ldexp(1.0, -L)};
    const auto n = grid(L);
    for (int a = 0; a < 3; ++a) p.n[a] = n[a];
    return p;
  }
  // every: all padded cells; else the interior cells and the halo cells that face another level.
  template <class Kernel>
  void visit_cells(const char* name, const Level& l, bool every, const Kernel& k) const {
    const BlockVisit<D, B, HaloView, Kernel> v{k, l.halo};
    using I = Kokkos::IndexType<index_t>;
    if (every) {
      Kokkos::parallel_for(name, Kokkos::RangePolicy<Exec, EveryCell, I>(0, index_t(Shape::cells) * l.nblocks), v);
      return;
    }
    Kokkos::parallel_for(name, Kokkos::RangePolicy<Exec, InteriorCells, I>(0, index_t(Shape::interior) * l.nblocks), v);
    if (l.halo.extent(0) > 0)
      Kokkos::parallel_for(name, Kokkos::RangePolicy<Exec, LevelHalos, I>(0, l.halo.extent(0)), v);
  }
  [[noreturn]] static void no_fv_force(const char* what) {
    throw std::logic_error(std::string("lattiflow::") + what + ": finite-volume scalars "
                           "(ScalarScheme::Weno5, Muscl, ...) are not supported yet");
  }
  bool any_buoyancy_field() const {
    return std::any_of(scalars_.begin(), scalars_.end(), [](const ScalarInfo& s) { return bool(s.buoyancy); });
  }
  bool has_force_formula() const { return !force_formula_.empty() || any_buoyancy_field(); }
  // The force depends on the state of the flow.
  bool force_reads_flow() const {
    return formula_has(force_formula_, Formula::VelocityX, Formula::Scalar) || any_buoyancy_field();
  }
  typename Level::ForceField& given_force(Level& l) { return any_fv() ? l.given : l.force; }
  // set() changes the formula or the buoyancy fields. New arrays: the state keeps those of its own force.
  template <class Set>
  void change_force(const Set& set) {
    const bool before = has_force_formula();
    for (int L = 0; L < num_levels(); ++L) store_scalar_values(L);  // the values that the force reads
    set();
    const bool now = has_force_formula(), flow = force_reads_flow();
    for (Level& l : levels_) {
      auto& f = given_force(l);
      if (!before) l.base = f;
      for (int a = 0; a < D; ++a) {
        f.f[a] = now ? CView("lattiflow::refined_force_formula", Shape::cells, l.nblocks) : l.base.f[a];
        for (auto* v : {&l.prev, &l.prev2})
          v->f[a] = flow ? CView("lattiflow::refined_force_prev", Shape::cells, l.nblocks) : CView();
      }
      if (!now) l.base = {};
    }
    force_known_ = false;
    Kokkos::fence();
    start_again();
  }
  // Before the first step: the state holds half the force of the step, so it is set again with the force
  // set now, and its velocity does not depend on the order of the calls.
  void start_again() {
    if (time_step_ != 0 || !restart_) return;
    const auto again = restart_;  // a copy: the call sets restart_
    again();
  }
  // The force at the time of the state, in every cell.
  void start_force(double time) {
    force_known_ = false;
    for (int L = 0; L < num_levels(); ++L) update_force(L, time, true);
    force_known_ = true;
  }
  // The force of level L for its step that ends at `time` (level-0 steps); fill_halos() has run.
  void update_force(int L, double time, bool every = false) {
    if (formula_has(force_formula_, Formula::Time, Formula::Time)) fill_force<double>(L, time, every);
    else fill_force<Real>(L, time, every);
  }
  template <class T>
  ForceValue<T> force_value(double time, int n) const {
    ForceValue<T> v;
    for (int a = 0; a < int(force_formula_.size()); ++a) v.formula[a] = Program<T>(force_formula_[a]);
    v.time = time;
    v.n = n;
    for (int s = 0; s < n; ++s) {
      v.buoyant[s] = bool(scalars_[s].buoyancy);
      v.reference[s] = scalars_[s].buoyancy_reference;
    }
    return v;
  }
  template <class T>
  void fill_force(int L, double time, bool every) {
    Level& l = levels_[L];
    const auto ib = ibm_.field(L);
    BlockForceFill<S, T, FView, CView, FlagView, TableView, Places, ScalarsT, SrcT, std::decay_t<decltype(ib)>> k;
    k.value = force_value<T>(time, int(l.sc.size()));
    k.flow = force_reads_flow();
    k.velocity = formula_has(force_formula_, Formula::VelocityX, Formula::VelocityZ);
    k.extrapolate = k.flow && force_known_;
    for (int s = 0; s < k.value.n; ++s) {
      k.c[s] = l.sc[s].c;
      for (int a = 0; a < D; ++a) k.b[s][a] = l.sc[s].b[a];
    }
    k.places = places(L);
    k.g = l.cur;
    k.flags = l.flags;
    k.table = table_;
    k.sc = scalars_for(L, true, true);
    k.src = sources(L, true);
    k.ib = ib;
    k.nu = state_viscosity(L);
    const auto& out = given_force(l);
    for (int a = 0; a < D; ++a) k.base[a] = l.base.f[a], k.force[a] = out.f[a], k.prev[a] = l.prev.f[a], k.prev2[a] = l.prev2.f[a];
    visit_cells("lattiflow::refined_force_formula", l, every, k);
  }
  // ---- viscosity per cell (formula/viscosity.hpp) --------------------------------------------------
  static constexpr int kViscosity = -2;  // `what` of values_on_device()
  bool has_viscosity() const { return !viscosity_formula_.op.empty(); }
  // Columns of the records: with a viscosity per cell the last one holds that of the last collision.
  int record_width() const { return kRecord<D> + (has_viscosity() ? 1 : 0); }
  void check_viscosity_support(const char* what) const {
    const char* no = nullptr;
    if (cfg_.smagorinsky != 0.0) no = "the Smagorinsky model (LES)";
    else if (cfg_.collision == Collision::HRR) no = "the HRR collision";
    else if (two_.on) no = "two fluids (a phase field)";
    else if (any_fv()) no = "finite-volume scalars (ScalarScheme::Weno5, Muscl, ...)";
    else if (next_porous_ > kFirstPorousId) no = "porous zones and porous shapes";
    if (no)
      throw std::logic_error(std::string("lattiflow::") + what + ": a viscosity per cell "
                             "(set_viscosity) cannot be combined with " + no + " yet");
  }
  ViscosityT viscosity_model() const {
    return {{cfg_.collision, Real(cfg_.trt_lambda), Real(0), Real(first_order() ? 0 : 1)}, {}, {}};
  }
  auto viscosity_fill(int L, const CView& rate) const {
    const Level& l = levels_[L];
    BlockViscosityFill<Shape, Real, CView, FlagView, Places> k{
        Program<Real>(viscosity_formula_), Real(nu_lowest_), Real(nu_highest_), l.omega, Real(std::ldexp(1.0, L)),
        places(L), l.flags, l.shear, rate, {}};
    for (int s = 0; s < int(l.sc.size()); ++s) k.c[s] = l.sc[s].c;
    return k;
  }
  // The rate of every cell of level L from the values now, for its next step.
  void update_viscosity(int L, const CView& rate) const {
    Kokkos::parallel_for("lattiflow::viscosity", Policy(0, index_t(Shape::interior) * levels_[L].nblocks),
                         viscosity_fill(L, rate));
  }
  void store_viscosity(int L, const MView& out) const {
    const Level& l = levels_[L];
    if (l.mom_cells.extent(0) > 0)
      Kokkos::parallel_for("lattiflow::store_viscosity", Policy(0, l.mom_cells.extent(0)),
                           ViscosityColumns<Real, CView, CellList, MView>{l.mom_cells, l.rate, CView(), out, kRecord<D>,
                                                                          Real(std::ldexp(1.0, L))});
  }
  void resize_records(Level& l) const {
    for (MView* m : {&l.mom_old, &l.mom_new}) {
      const MView now("lattiflow::moments", m->extent(0), record_width());
      const auto same = std::make_pair(0, kRecord<D>);
      Kokkos::deep_copy(Kokkos::subview(now, Kokkos::ALL, same), Kokkos::subview(*m, Kokkos::ALL, same));
      *m = now;
    }
  }
  // The shear rate of the velocity field, for the first step from a new state. Between two steps mom_old is
  // not read, and the halo cells are filled before they are.
  void start_shear() {
    const ViscosityT model = viscosity_model();
    for (const Level& l : levels_) Kokkos::deep_copy(l.mom_old, l.mom_new);
    for (int L = 0; L < num_levels(); ++L) fill_halos(L, Real(1), level_model(L, model));
    for (int L = 0; L < num_levels(); ++L) start_shear(L, level_model(L, model), reaction_sources(L));
  }
  // Defined in refined_advance.hpp, compiled in units of their own.
  template <class Model, class Src>
  void start_shear(int L, const Model& model, const Src& src);
  // For the outputs before the first step, which computes it again.
  void know_shear() const {
    if (levels_[0].shear.data() != nullptr && !shear_known_)
      const_cast<RefinedKokkosSolver*>(this)->start_shear();
  }

 public:  // CUDA lambdas need a public enclosing function
  // The viscosity of the interior cells of level L now, in units of level 0.
  void viscosity_values(int L, const ValuesView& d) const {
    Kokkos::deep_copy(d, (cfg_.tau - 0.5) / 3.0);
    if (!has_viscosity()) return;
    know_shear();
    CView rate = levels_[L].rate;
    if (!nu_fixed_) {
      rate = CView("lattiflow::viscosity_now", Shape::cells, levels_[L].nblocks);
      update_viscosity(L, rate);
    }
    const double third = std::ldexp(1.0 / 3.0, -L);
    Kokkos::parallel_for(
        "lattiflow::viscosity_values", Policy(0, index_t(Shape::interior) * levels_[L].nblocks),
        KOKKOS_LAMBDA(const index_t idx) {
          const int b = idx / Shape::interior, r = idx - index_t(b) * Shape::interior;
          int x, y, z;
          Shape::coords(r, x, y, z);
          d(b, r, 0) = (1.0 / double(rate(Shape::index(x, y, z), b)) - 0.5) * third;
        });
  }

 private:
  // The sources of level L from their formulas at `time`.
  void fill_sources(int L, double time, bool every = true) { fill_sources(levels_[L], L, time, every); }
  void fill_sources(const Level& l, int L, double time, bool every = true) {
    for (int s = 0; s < int(l.sc.size()); ++s)
      if (!scalars_[s].q_formula.op.empty())
        visit_cells("lattiflow::refined_source_formula", l, every,
                    BlockSourceFill<double, CView, FlagView, Places>{Program<double>(scalars_[s].q_formula), time,
                                                                     places(l, L), l.flags, l.sc[s].q});
  }
  // The same for a grid that changes (refined_rebuild.hpp): the force on level L of the next blocks, l,
  // from the arrays of the old ones and the moments of the new ones; then in the halo cells that face
  // another level. blocks: per new block the old one or -1, and its slot in mom.
  using BlockList = Kokkos::View<int* [2], Kokkos::LayoutRight, DeviceT>;
  template <class T>
  void new_force(int L, const Level& old, Level& l, const BlockList& blocks, const MView& mom);
  void halo_force(int L, const BlockList& blocks, const NbrView& was);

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
      if (!g || scalars_[s].expansion == 0.0 || scalars_[s].fv) continue;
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
      t.ref[s] = Real(scalars_[s].reference);
    }
    return t;
  }

  void alloc_scalar(int s) {
    if (scalars_[s].fv) {
      alloc_fv(s);
      return;
    }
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

  // Interface moments of every level at the current time (after a reset): from the
  // old buffers, as after a step. The current ones hold the force and the sources of
  // the last collision already, and these differ between the levels.
  void init_moments() {
    for (int L = 0; L < num_levels(); ++L) {
      store_moments(L, levels_[L].old, scalars_for(L, false));
      Kokkos::deep_copy(levels_[L].mom_old, levels_[L].mom_new);
    }
    Kokkos::fence();
  }

  // Rows of the records of `level` that belong to fluid cells.
  std::vector<int> fluid_records(int level) const {
    const Level& l = levels_[level];
    const auto cells = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), l.mom_cells);
    const auto f = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), l.flags);
    std::vector<int> rows;
    for (int k = 0; k < int(cells.extent(0)); ++k)
      if (!is_boundary(f(cells(k, 0), cells(k, 1)))) rows.push_back(k);
    return rows;
  }

  // Interface moments of scalar s alone, old and new, after set_scalar. The
  // records of the flow and of the other scalars stay those of the last step.
  void init_scalar_moments(int s) {
    for (int L = 0; L < num_levels(); ++L) {
      Level& l = levels_[L];
      if (l.mom_cells.extent(0) == 0) continue;
      const MView both[2] = {l.mom_new, l.mom_old};  // a plain array: nvcc rejects a braced list here
      for (const MView& out : both) {
        with_sources(L, [&](const auto& src) { store_moments(L, l.old, scalars_for(L, false), out, s, src); });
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

  // Mark the cells inside the bodies with their ids, over what the geometry
  // gives, in the order of add_geometry(), as Solver (arguments as
  // eval_geometry). A body is rasterised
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
              if (r->has(wrapped(c[0] + cx, g[0]), wrapped(c[1] + cy, g[1]),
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

  static void require_free(std::size_t need) {
    const std::size_t avail = free_device_bytes<Exec>();
    if (need > avail)
      throw std::runtime_error("lattiflow: the refined grid needs " +
                               std::to_string(need / 1073741824.0) + " GiB but only " +
                               std::to_string(avail / 1073741824.0) + " GiB is free on " +
                               Exec::name());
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

    require_free(memory_bytes());
    make_tables<D, B>(BlockTree<D>(nb_, t), t, geometry_eval());
    make_wall_links(t);

    has_boundaries_ = false;
    for (const LevelTables& tl : t)
      for (CellId id : tl.flags) has_boundaries_ = has_boundaries_ || id != kFluid;
    for (int L = 0; L < nlev; ++L) {
      Level& l = levels_[L];
      LevelTables& tl = t[L];
      l.fluid = tl.fluid;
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
      if (has_boundaries_ && kOnCpu<Exec>) find_near(l);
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
      if constexpr (kOnCpu<Exec>) sort_records(l);
      l.stencil = CellList("lattiflow::stencils", nm, kStencil);  // zero = no neighbour data
      auto hs = Kokkos::create_mirror_view(l.stencil);
      for (const auto& s : tl.stencils)
        for (int j = 0; j < kStencil; ++j) hs(s[0], j) = s[1 + j];
      Kokkos::deep_copy(l.stencil, hs);
      l.mom_old = MView("lattiflow::moments_old", nm, record_width());
      l.mom_new = MView("lattiflow::moments_new", nm, record_width());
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
      eval_profiles(L, l.coords, [](int) { return true; }, ids, [&](int p, int b, const double* u) {
        for (int a = 0; a < 3; ++a) h(p, a, b) = Real(u[a]);
      });
      Kokkos::deep_copy(l.bc_u, h);
    }
  }
  // The same for the blocks b at `coords` with wanted(b): put(padded cell, b, u) for each such cell,
  // ids(padded cell, b).
  template <class Wanted, class Ids, class Put>
  void eval_profiles(int L, const std::vector<std::array<int, 3>>& coords, const Wanted& wanted,
                     const Ids& ids, const Put& put) const {
    const int n[3] = {cfg_.nx << L, cfg_.ny << L, D == 3 ? cfg_.nz << L : 1};
    const double hL = std::ldexp(1.0, -L);
    for (const auto& [id, fn] : profiles_) {
      std::vector<double> x, y, z;
      std::vector<std::array<int, 2>> at;  // (padded cell, block)
      for (int b = 0; b < int(coords.size()); ++b)
        for (int p = 0; p < (wanted(b) ? Shape::cells : 0); ++p) {
          if (ids(p, b) != id) continue;
          const int c[3] = {p % kP - 1, (p / kP) % kP - 1, D == 3 ? p / (kP * kP) - 1 : 0};
          double r[3] = {0.0, 0.0, 0.0};
          for (int d = 0; d < D; ++d)
            r[d] = (((coords[b][d] * B + c[d]) % n[d] + n[d]) % n[d] + 0.5) * hL;
          x.push_back(r[0]);
          y.push_back(r[1]);
          z.push_back(r[2]);
          at.push_back({p, b});
        }
      std::vector<double> u(3 * at.size(), 0.0);
      if (!at.empty()) fn(at.size(), x.data(), y.data(), z.data(), u.data());
      for (std::size_t k = 0; k < at.size(); ++k) put(at[k][0], at[k][1], &u[3 * k]);
    }
  }

  // Moments of level L's interface cells, pulled from `g` and the scalars'
  // h_in (post-collision at the previous time) into mom_new; the previous
  // mom_new becomes mom_old.
  void store_moments(int L, const FView& g, const ScalarsT& sc) {
    Level& l = levels_[L];
    std::swap(l.mom_old, l.mom_new);
    if (l.mom_cells.extent(0) == 0) return;
    with_sources(L, [&](const auto& src) { store_moments(L, g, sc, l.mom_new, -1, src); });
  }
  // The records into `out`; only >= 0: those of this scalar alone. src: the
  // level's sponge and scalar sources, or NoBlockSources.
  // Defined in refined_advance.hpp, compiled in units of their own.
  template <class Src>
  void store_moments(int L, const FView& g, const ScalarsT& sc, const MView& out, int only,
                     const Src& src);
  template <class Src>  // its kernel
  auto moments_kernel(int L, const FView& g, const ScalarsT& sc, const MView& out, int only,
                      const Src& src) const;
  // The records of a level by rows of cells, for the kernels of a CPU (RowRecords).
  void sort_records(Level& l) {
    constexpr int rows = Shape::interior / B;  // of a block
    const int n = int(l.mom_cells.extent(0));
    l.row_first = IndexList("lattiflow::row_first", index_t(rows) * l.nblocks + 1);
    l.row_records = CellList("lattiflow::row_records", n, 2);
    const auto row = [&](int k) {
      const int p = l.mom_cells(k, 0);
      return index_t(l.mom_cells(k, 1)) * rows + (p / kP) % kP - 1 + (D == 3 ? p / (kP * kP) - 1 : 0) * B;
    };
    std::vector<index_t> next(l.row_first.extent(0) + 1, 0);
    for (int k = 0; k < n; ++k) ++next[row(k) + 2];
    for (std::size_t r = 1; r < next.size(); ++r) next[r] += next[r - 1];
    for (int k = 0; k < n; ++k) {
      const index_t to = next[row(k) + 1]++;
      l.row_records(to, 0) = l.mom_cells(k, 0) % kP - 1;
      l.row_records(to, 1) = k;
    }
    for (std::size_t r = 0; r < l.row_first.extent(0); ++r) l.row_first(r) = next[r];
  }

  // ---- finite-volume scalars (refined_weno.hpp) -------------------------------------
  // Their values live in fv_; Level::Scalar::c is a copy for the outputs, and
  // the populations h stay empty. The flow feels them through the force per cell:
  // force = given force (set_body_force_field) + buoyancy at the middle of the window (fv_force()),
  // so its kernels and the level interfaces need nothing else.
  bool any_fv() const { return !fv_.levels.empty(); }
  void no_populations(int s, const char* what) const {
    if (info(s, what).fv)
      throw std::invalid_argument(std::string("lattiflow::") + what + ": scalar " +
                                  std::to_string(s) + " uses " + fv_name(info(s, what).scheme) +
                                  " and has no populations (its value is scalar(level, s))");
  }
  // The explicit update of the finest level needs 2^L D 4 dim <= 1.
  void fv_check_diffusivity(double d, const char* what) const {
    const double most = std::ldexp(0.25 / D, -std::max(0, num_levels() - 1));
    if (d > most)
      throw std::invalid_argument(
          std::string("lattiflow::") + what + ": a finite-volume scalar needs diffusivity <= " +
          "1 / (4 dim 2^L) = " + std::to_string(most) + " with finest level L = " +
          std::to_string(std::max(0, num_levels() - 1)) + " (got " + std::to_string(d) +
          "); use ScalarScheme::Lattice for a diffusive scalar");
  }

  void alloc_fv(int s) {
    fv_check_diffusivity(scalars_[s].diffusivity, "add_scalar");
    if (!any_fv()) {
      std::vector<std::vector<std::array<int, 3>>> coords;
      std::vector<NbrView> nbr;
      std::vector<Kokkos::View<CellId**, Kokkos::LayoutLeft, Kokkos::HostSpace>> ids;
      for (const Level& l : levels_) {
        coords.push_back(l.coords);
        nbr.push_back(l.nbr);
        ids.push_back(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), l.flags));
      }
      fv_.build(nb_, coords, nbr, [&](int L, int b, int x, int y, int z) {
        return ids[L](Shape::index(x, y, z), b);
      });
      fv_geometry(ids);
      for (Level& l : levels_) l.given = l.force;
      for (Level& l : levels_) l.given_state = l.force_state;
    }
    fv_.add(s, scalars_[s].scheme, scalars_[s].prandtl);
    fv_.set_bounds(s, scalars_[s].lo, scalars_[s].hi);
    for (Level& l : levels_)
      l.sc.push_back({FView(), FView(), CView("lattiflow::refined_c", Shape::cells, l.nblocks)});
  }

  // Whether there are porous zones.
  template <class Ids>
  void fv_geometry(const std::vector<Ids>& ids) {
    fv_porous_ = false;
    for (int L = 0; L < num_levels(); ++L)
      for (int b = 0; b < levels_[L].nblocks; ++b)
        for (int p = 0; p < Shape::cells; ++p)
          if (ids[L](p, b) >= kFirstPorousId) fv_porous_ = true;
  }

  // What run() cannot do with finite-volume scalars (empty: all is supported).
  std::string fv_unsupported() const {
    if (ibm_.num_bodies() > 0) return "immersed bodies (IBM)";
    if (brinkman_) return "a Brinkman field (set_brinkman)";
    if (fv_porous_) return "porous zones (add_porous)";
    return "";
  }

  // One letter per scalar, in the order of ScalarScheme: in checkpoints, so do not change them.
  std::string fv_schemes() const {
    std::string t;
    for (const ScalarInfo& s : scalars_) t += "lwmnuvc"[int(s.scheme)];
    return t;
  }

  // New values of scalar s, given in Level::Scalar::c (interior cells).
  void set_fv_values(int s) {
    for (int L = 0; L < num_levels(); ++L) fv_copy(L, s, true);
    fv_.new_values(s);
    fv_.refresh(s, scalars_[s].diffusivity, table_);
    update_fv_force(true);
    Kokkos::fence();
  }

 public:  // used in the signature of fv_force()
  // Buoyancy coefficients of the finite-volume scalars: F += b (C - ref), level-0 units.
  struct FvBuoyancy {
    double b[kMaxScalars][3] = {}, ref[kMaxScalars] = {};
    bool any = false;
    bool operator==(const FvBuoyancy& o) const {
      for (int s = 0; s < kMaxScalars; ++s) {
        if (ref[s] != o.ref[s]) return false;
        for (int a = 0; a < 3; ++a)
          if (b[s][a] != o.b[s][a]) return false;
      }
      return true;
    }
  };
 private:
  FvBuoyancy fv_buoyancy() const {
    FvBuoyancy m;
    for (int s = 0; s < int(scalars_.size()); ++s) {
      if (!scalars_[s].fv) continue;
      for (int a = 0; a < 3; ++a) {
        m.b[s][a] = -gravity_[a] * scalars_[s].expansion;
        if (m.b[s][a] != 0.0) {
          m.any = true;
          m.ref[s] = scalars_[s].reference;
        }
      }
    }
    return m;
  }
  // The force per cell from the present values. New coefficients or a new given
  // force go to new arrays: force_state keeps the force of the last step (see
  // start_changed_force()). `values`: the scalars were set, which changes both.
  void update_fv_force(bool values) {
    const FvBuoyancy now = fv_buoyancy();
    bool same = now == fv_force_b_;
    for (const Level& l : levels_)
      for (int a = 0; a < D; ++a) same = same && l.force_given.f[a].data() == l.given.f[a].data();
    if (same && !values) return;
    for (int L = 0; L < num_levels(); ++L) {
      Level& l = levels_[L];
      const bool aliased = l.force.f[0].data() == l.force_state.f[0].data();
      if (values && fv_state_b_.any) fv_force(L, l.force_state, l.given_state, fv_state_b_, 0.0);
      if (same && aliased) continue;
      l.force_given = l.given;
      if (now.any) {
        for (int a = 0; a < D; ++a)
          l.force.f[a] = CView("lattiflow::refined_fv_force", Shape::cells, l.nblocks);
        fv_force(L, l.force, l.given, now, 0.0);
      } else {
        l.force = l.given;
      }
    }
    fv_force_b_ = now;
  }

  // The windows of all levels, at the start of one of level 0 with `left` steps to go in
  // run(): a power of two of flow steps, on a finer level at most twice as many as on the next
  // coarser one, within the limits
  //   m sum_a |rho u_a| <= 1/2 in every cell, 4 dim m D_L <= 1, m sigma <= 1/4,
  // and m fv_loss() <= 1 for the schemes other than Weno5 and with bounds. With limited face values or
  // bounds, no window ends within one of the next coarser level (refined_weno.hpp): the finest level would
  // hold the others at 2, 1, 1, .. steps. If all scalars have limited face values, level L can take 4 2^L steps.
  // With an eddy diffusivity, D_L is the diffusivity plus twice the largest eddy diffusivity of the
  // windows before (it can grow); the first windows of run(), where it is not known, have one step.
  void fv_windows(int left) {
    fv_.new_window();
    bool limited = false, all = true;
    for (const ScalarInfo& s : scalars_) {
      limited |= fv_limited(s.scheme) || s.bounded();
      all &= !s.fv || fv_limited(s.scheme);
    }
    for (int L = 0; L < num_levels(); ++L) {
      const double flux = fv_largest_flux(L);
      double worst = 2.0 * flux;
      for (const ScalarInfo& s : scalars_) {
        if (!s.fv) continue;
        const double d = std::ldexp(s.diffusivity, L) +
                         (s.prandtl > 0.0 ? 2.0 * fv_.levels[L].eddy / s.prandtl : 0.0);
        worst = std::max(worst, 4.0 * D * d);
        if (sponge_on() && s.relax) worst = std::max(worst, 4.0 * sponge_max_[L]);
        if (s.scheme != ScalarScheme::Weno5 || s.bounded())
          worst = std::max(worst, fv_loss<D>(flux, d, sponge_on() && s.relax ? sponge_max_[L] : 0.0));
      }
      fv_.levels[L].eddy = 0.0;
      const int most = L > 0 ? 2 * fv_.levels[L - 1].m : left;
      int& m = fv_.levels[L].m;
      m = all ? kFvMaxLevelWindow << L : kFvMaxLevelWindow;
      while (m > 1 && (m > most || m * worst > 1.0)) m /= 2;
    }
    for (int L = num_levels() - 2; limited && L >= 0; --L)
      fv_.levels[L].m = std::min(fv_.levels[L].m, std::max(1, fv_.levels[L + 1].m / 2));
  }

  // The finite-volume scalars after a flow step of level L: l.old holds the populations
  // that it streamed, l.cur what they became. True if it closed the window of the level.
  bool fv_step(int L) {
    fv_links(L);
    if (++fv_.levels[L].done < fv_.levels[L].m) return false;
    fv_.levels[L].bc_u = levels_[L].bc_u;
    fv_.close_eddy(L);
    fv_.face_mass(L);
    bool limited = false;
    for (const ScalarInfo& sc : scalars_) limited |= fv_limited(sc.scheme) || sc.bounded();
    const double out = limited ? fv_.outflow(L) : 0.0;
    const double scale = std::ldexp(1.0, -L);
    for (int s = 0; s < int(scalars_.size()); ++s) {
      const ScalarInfo& sc = scalars_[s];
      if (!sc.fv) continue;
      typename Weno::Source src;
      src.q = levels_[L].sc[s].q;
      if (sponge_on() && sc.relax) {
        src.sig = levels_[L].sponge.sig;
        src.rate_max = sponge_max_[L];
      }
      src.tf = levels_[L].sc[s].tf;
      src.target = sc.target;
      src.rate = sc.rate * scale;
      for (int a = 0; a < 3; ++a) src.g[a] = sc.g[a] * scale;
      fv_.step(L, s, std::ldexp(sc.diffusivity, L), src, out, table_);
    }
    fv_.moved(L);
    return true;
  }

  void start_fv() {
    const std::string no = fv_unsupported();
    if (!no.empty())
      throw std::logic_error("lattiflow::run: finite-volume scalars (ScalarScheme::Weno5, Muscl, ...) "
                             "do not support " + no + " yet");
    for (const ScalarInfo& s : scalars_)
      for (int L = 0; s.fv && s.relax && sponge_on() && L < num_levels(); ++L)
        fv_check_sponge<D>(s.scheme, sponge_max_[L], std::ldexp(s.diffusivity, L));
    for (auto& l : fv_.levels) l.eddy = std::numeric_limits<double>::infinity();
    update_fv_force(false);
  }

 public:  // CUDA lambdas need a public enclosing function
  // Defined in refined_advance.hpp, compiled once per block size (group fv).
  // Copies the interior cells of scalar s: Level::Scalar::c to fv_ or back.
  void fv_copy(int L, int s, bool to_fv);
  // out = given + 2^-L sum_s b_s (C_s - ref_s) in the cells of the blocks and their
  // halo, with C_s = C + ahead (C - C_old).
  void fv_force(int L, const typename Level::ForceField& out, const typename Level::ForceField& given,
                const FvBuoyancy& m, double ahead);
  // Adds the mass that the links carried through the faces in the last flow step to that of
  // the window; at its end the density before and after it, and what left through the
  // boundaries (link_flux.hpp).
  void fv_links(int L);
  // Largest sum over the axes of |rho u| in a cell.
  double fv_largest_flux(int L) const;
  // The cells of a level beside a boundary cell, as in KokkosSolver::find_near().
  void find_near(Level& l) {
    l.inner_ids = FlagView("lattiflow::inner_ids", Shape::cells, l.nblocks);
    const FlagView flags = l.flags, inner = l.inner_ids;
    l.near_cells = list_cells<Exec, IndexList>(
        "lattiflow::near_cells", Shape::interior * index_t(l.nblocks),
        KOKKOS_LAMBDA(const index_t idx) {
          const int b = idx / Shape::interior;
          int x, y, z;
          Shape::coords(idx - b * Shape::interior, x, y, z);
          const auto id = [&](const int(&o)[3]) {
            return flags(Shape::index(x + o[0], y + o[1], z + o[2]), b);
          };
          const bool near = fv_near_boundary<S>(id) || near_porous<S>(id);
          inner(Shape::index(x, y, z), b) = near ? CellId(1) : flags(Shape::index(x, y, z), b);
          return near;
        });
  }

 private:

  // ---- time stepping -----------------------------------------------------
  bool first_order() const { return cfg_.forcing == ForceTerm::FirstOrder; }

  // run() without the fences and the bookkeeping of finish_run().
  // The default BGK without LES runs the plain collide() (BgkOnly).
  void advance(int steps) {
    if (brinkman_ && next_porous_ > kFirstPorousId)
      throw std::logic_error("lattiflow::run: set_brinkman() does not support porous zones "
                             "(add_porous)");
    if (sponge_on() && next_porous_ > kFirstPorousId &&
        (sponge_w_[0] != 1.0 || sponge_w_[1] != 1.0 || sponge_w_[2] != 1.0 || sponge_w_[3] != 0.0 ||
         sponge_w_[4] != 0.0 || sponge_w_[5] != 0.0))
      throw std::logic_error("lattiflow::run: a rotation, or a drag that differs between the "
                             "components, does not support porous zones (add_porous)");
    if (sponge_on() && ibm_.num_bodies() > 0)
      throw std::logic_error("lattiflow::run: sponge layers (set_sponge) and Brinkman fields "
                             "(set_brinkman) cannot be combined with immersed (IBM) bodies yet");
    if (rotation_on() && (ibm_.num_bodies() > 0 || next_porous_ > kFirstPorousId || two_.on))
      throw std::logic_error("lattiflow::run: a rotation that differs from plane to plane "
                             "(set_rotation_profile, a Stokes drift) cannot be combined with "
                             "immersed (IBM) bodies, porous zones or two fluids");
    if (two_.on && any_stress())
      throw std::logic_error("lattiflow::run: a stress on a free-slip boundary is not available "
                             "with two fluids (add_phase_field), where every boundary is a wall");
    for (const Level& l : levels_) updates_ += std::ldexp(double(l.fluid), int(&l - &levels_[0])) * steps;
    if (two_.on) return advance_two_fluids(steps);
    if (steps > 0) restart_ = nullptr;
    if (steps > 0 && has_force_formula() && !force_known_) start_force(double(time_step_));
    if (steps > 0 && any_fv()) start_fv();
    if (steps > 0) start_changed_force();
    if (steps > 0) mark_state();  // the force of the last step, for the outputs
    if (steps > 0) sync_sponge_state();
    if (has_viscosity()) {
      check_viscosity_support("run");
      if (steps > 0 && levels_[0].shear.data() != nullptr && !shear_known_) start_shear();
      advance(steps, true, viscosity_model());
      if (steps > 0) shear_known_ = true;
      return;
    }
    const bool general = has_boundaries_ || any_force() || sources_on() || planes_on();
    if (cfg_.collision == Collision::BGK && cfg_.smagorinsky == 0.0 && !first_order())
      advance(steps, general, BgkOnly{});
    else if (cfg_.collision == Collision::HRR)
      advance(steps, general, HrrModel<Real>{Real(cfg_.hrr_sigma)});
    else {
      const CollisionModel<Real> model{cfg_.collision, Real(cfg_.trt_lambda),
                                       Real(cfg_.smagorinsky * cfg_.smagorinsky),
                                       Real(first_order() ? 0 : 1)};
      if (any_eddy(scalars_))
        advance(steps, general, eddy_model<SS>(model, scalars_));
      else
        advance(steps, general, model);
    }
  }

  void finish_run(int steps, double seconds) {
    last_seconds_ = seconds;
    last_mlups_ = (steps > 0 && last_seconds_ > 0) ? updates_ / last_seconds_ / 1e6 : 0.0;
  }

  // The time steps with one collision model: the kernels for the terms in use.
  template <class Model>
  void advance(int steps, bool general, const Model& model) {
    bool lattice = false;  // scalars with populations
    for (const ScalarInfo& s : scalars_) lattice = lattice || !s.fv;
    for (int s = 0; s < steps; ++s) {
      if (ibm_.active()) ibm_.begin_step();
      if (any_fv() && fv_.levels[0].done == 0) fv_windows(steps - s);
      if constexpr (kIsEddy<Model> || kIsViscosity<Model>)  // one kernel for all cases
        step_level<true, true>(0, Real(0), double(time_step_), model);
      else if (lattice)
        step_level<true, true>(0, Real(0), double(time_step_), model);
      else if (general)
        step_level<true, false>(0, Real(0), double(time_step_), model);
      else
        step_level<false, false>(0, Real(0), double(time_step_), model);
      ++time_step_;
    }
    for (int s = 0; steps > 0 && s < int(scalars_.size()); ++s)  // for the outputs
      for (int L = 0; scalars_[s].fv && L < num_levels(); ++L) fv_copy(L, s, false);
  }

  // One step of level L (t -> t + dt_L), then two steps of level L + 1. Each
  // sub-step is its own function so that extra physics plugs in at one place
  // (docs/algorithms/refined_step.md, "Where extra physics goes").
  // w: weight of the coarser level's new records at the start of this step; t: its time in level-0 steps.
  template <bool General, bool Scalars, class Model>
  void step_level(int L, Real w, double t, const Model& model) {
    Level& l = levels_[L];
    const Model here = level_model(L, model);
    const bool formula = has_force_formula();
    if (!formula) window_force(L);
    fill_halos(L, w, here);
    if (formula) {  // the halo cells hold the force of the time t, the collision takes that of the end
      update_force(L, t + std::ldexp(1.0, -L));
      window_force(L);
    }
    fill_sources(L, t + std::ldexp(1.0, -L), false);
    if constexpr (kIsViscosity<Model>)
      if (!nu_fixed_) update_viscosity(L, l.rate);
    if (any_fv() && fv_.levels[L].done == 0) fv_.start_eddy(L);
    if (ibm_.on(L)) ibm_forcing(L);
    stream_collide<General, Scalars>(L, here);
    std::swap(l.cur, l.old);
    for (auto& s : l.sc) std::swap(s.h, s.h_old);
    if (ibm_.on(L)) {
      ibm_.advect(L, l.cur, 1.0 / (3.0 * state_viscosity(L) + 0.5));
      ibm_.move(L);
    }
    if (kByRows<Model> && !reactions_on())  // stream_collide() has written them
      std::swap(l.mom_old, l.mom_new);
    else
      store_moments(L, l.old, scalars_for(L, false));
    if constexpr (kIsViscosity<Model>) store_viscosity(L, l.mom_new);
    const bool closed = any_fv() && fv_step(L);
    if (L + 1 < num_levels()) {
      step_level<General, Scalars>(L + 1, Real(0), t, model);
      step_level<General, Scalars>(L + 1, Real(0.5), t + std::ldexp(0.5, -L), model);
    }
    if (closed) fv_.finish(L, table_);
  }
  // The buoyancy of the finite-volume scalars at the middle of their window, added to the given force: at
  // the start of a window, with a formula in every step.
  void window_force(int L) {
    if (!fv_force_b_.any || (fv_.levels[L].done != 0 && !has_force_formula())) return;
    const auto& v = fv_.levels[L];
    fv_force(L, levels_[L].force, levels_[L].given, fv_force_b_,
             0.5 * v.m * std::ldexp(1.0, -L) / (v.t_now - v.t_old));
  }

  // Lambda of TRT / MRT on level L.
  Real odd_lambda(int L) const {
    return Real(bounded_lambda(cfg_.trt_lambda, tau(L)));
  }
  template <class Model>
  Model level_model(int L, Model m) const {
    if constexpr (kIsViscosity<Model>) {  // Lambda is bounded in each cell
      m.rate = {levels_[L].rate};
      m.shear = {levels_[L].shear};
    } else if constexpr (std::is_base_of_v<CollisionModel<Real>, Model>) {
      m.lambda = odd_lambda(L);
    }
    return m;
  }

  // Halo cells of level L that face another level, at time t (w: weight of
  // the coarse level's new moments). Same-level neighbours are read in place.
  template <class Model>
  void fill_halos(int L, Real w, const Model& model) {
    if constexpr (kIsViscosity<Model>)
      fill_halos(L, w, model, reaction_sources(L));
    else
      with_sources(L, [&](const auto& src) { fill_halos(L, w, model, src); });
  }
  // src: the level's sponge and scalar sources, or NoBlockSources.
  // Defined in refined_advance.hpp, compiled in units of their own.
  template <class Model, class Src>
  void fill_halos(int L, Real w, const Model& model, const Src& src);

  // Stream + collide the interior cells of level L: l.cur -> l.old. On a CPU by rows of cells
  // (refined_rows.hpp), with the records of store_moments() on the way, except for HRR, with
  // an eddy diffusivity and with D3Q27. One level alone goes cell by cell like the regular solver
  // and gives its numbers, bit for bit.
  template <class Model>
  static constexpr bool kByRows =  // not D3Q27: its rows take too long to compile
      kOnCpu<Exec> && !kIsHrr<Model> && !kIsEddy<Model> && !kIsViscosity<Model> && S::Q != 27;
  template <bool General, bool Scalars, class Model>
  void stream_collide(int L, const Model& model) {
    if constexpr (kIsViscosity<Model>) {
      stream_collide<General, Scalars>(L, model, reaction_sources(L));
    } else {
    if constexpr (Scalars)
      if (reactions_on()) {
        stream_collide<General, Scalars>(L, model, reaction_sources(L));
        return;
      }
    if constexpr (General) {  // a force per cell, a sponge or scalar sources: their own kernels
      if (planes_on()) {  // a stress on a free-slip face: the kernels with it
        stream_collide<General, Scalars>(L, model, plane_sources(L));
        return;
      }
      if (kIsEddy<Model> || sources_on()) {
        stream_collide<General, Scalars>(L, model, sources(L));
        return;
      }
    }
    if constexpr (!kIsEddy<Model>) stream_collide<General, Scalars>(L, model, NoBlockSources{});
    }
  }
  // Defined in refined_advance.hpp, compiled in units of their own.
  template <bool General, bool Scalars, class Model, class Src>
  void stream_collide(int L, const Model& model, const Src& src);

  // IBM force field of level L for its next step (refined_ibm.hpp).
  void ibm_forcing(int L) {
    const Level& l = levels_[L];
    const Real scale = Real(std::ldexp(1.0, -L));
    const Real f[3] = {Real(force_[0]) * scale, Real(force_[1]) * scale, Real(force_[2]) * scale};
    ibm_.forcing(L, l.cur, l.flags, l.nbr, scalars_for(L, true), f, grid(L), sources(L),
                 state_viscosity(L));
  }

  // Cells of a level whose centre is inside an immersed body: the volume of
  // the fluid that moves with it, counted as Solver does (no links: q = 1).
  template <class Body>
  typename RefinedIbm<S, Exec, Real, B>::VolumeFn inside_cells(const Body& body,
                                                               const Placement& place) const {
    return [this, w = make_wall_body(kFluid, body, place)](int L) {
      Directions rest;
      rest.q = 1;
      const WallRaster r = rasterize_body(w, L, grid(L), D, rest);
      return double(std::count(r.inside.begin(), r.inside.end(), 1));
    };
  }

  CellId add_ibm(typename RefinedIbm<S, Exec, Real, B>::MarkerFn markers,
                 typename RefinedIbm<S, Exec, Real, B>::VolumeFn volume, const GeometryOptions& o) {
    const CellId id = add_boundary({BoundaryType::Wall});  // an id only: no cell is marked
    try {
      ibm_.add(id, std::move(markers), std::move(volume), o);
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
  // 1 velocity (dim components), 2 + s scalar s; with two fluids 2 phi, 3 pressure.
  std::vector<double> sample(int M, int what) const {
    require_built(what == 0 ? "density" : what == 1 ? "velocity" : "scalar");
    const auto n = grid(M);
    const std::size_t N = std::size_t(n[0]) * n[1] * n[2];
    const int nc = what == 1 ? D : 1;
    std::vector<double> out(N * nc, 0.0);
    const bool mean = has_boundaries_ && M < num_levels() - 1;  // some cells cover finer ones
    std::vector<HostValues> ids;
    std::vector<char> fluid(mean ? N : 0, 0);
    std::vector<double> part(mean ? N : 0, 0.0);
    for (int L = 0; mean && L < num_levels(); ++L) {
      ids.push_back(block_values(L, kCellId));
      for_each_sample(L, M, [&](int b, int r, std::size_t o, double) {
        if (!is_boundary(CellId(ids[L](b, r, 0)))) fluid[o] = 1;
      });
    }
    for (int L = 0; L < num_levels(); ++L) {
      const auto hd = block_values(L, what);
      for_each_sample(L, M, [&](int b, int r, std::size_t o, double wgt) {
        if (mean) {
          if (fluid[o] && is_boundary(CellId(ids[L](b, r, 0)))) return;
          part[o] += wgt;
        }
        for (int c = 0; c < nc; ++c) out[c * N + o] += wgt * hd(b, r, c);
      });
    }
    for (std::size_t o = 0; o < part.size(); ++o)
      if (part[o] > 0.0 && part[o] != 1.0)
        for (int c = 0; c < nc; ++c) out[c * N + o] /= part[o];
    return out;
  }

  LevelBox level_box(int L) const override {
    require_built("level_box");
    if (L < 0 || L >= num_levels())
      throw std::out_of_range("lattiflow::level_box: level " + std::to_string(L) + " out of range");
    const Level& l = levels_[L];
    LevelBox box;
    if (l.coords.empty()) return box;  // refined everywhere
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
    if (field >= kScalar) {
      no_two_fluids("scalar");
      info(field - kScalar, "level_values");
    }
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

  // The velocity of inlet cell (p, b) with a profile (set_boundary_profile).
  KOKKOS_INLINE_FUNCTION static void profile_velocity(const TableView& t, const FlagView& f,
                                                      const FView& bc_u, int p, int b, double* v) {
    const CellId id = f(p, b);
    if (bc_u.data() == nullptr || !is_boundary(id) || !t(id).profile) return;
    for (int a = 0; a < D; ++a) v[a] = double(t(id).amp) * double(bc_u(p, a, b));
  }

  // The same on the device, into d(block, interior cell, component).
  void values_on_device(int L, int what, const ValuesView& d) const {
    if (what == kViscosity) return viscosity_values(L, d);
    if (two_.on && what >= 0) return phase_values(L, what, d);
    {
      const Level& l = levels_[L];
      const FView g = l.cur;
      const FlagView f = l.flags;
      const TableView t = table_;
      // The force of the last step (state_force_), buoyancy included.
      const ScalarsT sc = scalars_for(L, true, true);
      const Real fx = sc.buoy.f0[0], fy = sc.buoy.f0[1], fz = sc.buoy.f0[2];
      const int s = what - 2;
      const double nu = state_viscosity(L), lv = std::ldexp(1.0, -L);
      const FView h = s >= 0 ? l.sc[s].h : FView();
      const auto ib = ibm_.field(L);
      const SrcT src = sources(L, true);  // the sponge of the last step
      const FView bc_u = l.bc_u;
      Kokkos::parallel_for(
          "lattiflow::refined_sample", Policy(0, Shape::interior * l.nblocks),
          KOKKOS_LAMBDA(const index_t idx) {
            const int b = idx / Shape::interior, r = idx - b * Shape::interior;
            int x, y, z;
            Shape::coords(r, x, y, z);
            double v[3] = {0, 0, 0};
            block_cell_values<S, SS>(g, h, f, t, sc, fx, fy, fz, nu, lv, what,
                                     Shape::index(x, y, z), b, v, ib, src);
            if (what == 1) profile_velocity(t, f, bc_u, Shape::index(x, y, z), b, v);
            for (int a = 0; a < 3; ++a) d(b, r, a) = v[a];
          });
    }
  }

  // ---- post-processing: fields on the uniform level-M grid for LevelPost --------
  // `what` of values_on_device() for a field name, or -1.
  int field_index(const std::string& name) const {
    if (name == "viscosity") return kViscosity;
    if (name == "density") return 0;
    if (name == "velocity") return 1;
    if (two_.on && (name == "phase" || name == "pressure")) return name == "phase" ? 2 : 3;
    if (name != "scalar" && name.rfind("scalar:", 0) != 0) return -1;
    char* end = nullptr;
    const std::string digits = name == "scalar" ? "0" : name.substr(7);
    const long s = std::strtol(digits.c_str(), &end, 10);
    if (digits.empty() || *end != '\0')
      throw std::invalid_argument("lattiflow: bad scalar name '" + name + "' (use scalar:<index>)");
    no_two_fluids("scalar");
    info(int(s), name.c_str());
    return 2 + int(s);
  }

  // Cell ids: of every block (block, cell, 0), and on the uniform grids of
  // levels 0 .. M. A cell of such a grid that covers finer cells is a boundary
  // cell only if they all are; one inside a coarser cell has that cell's id.
  struct GridIds {
    std::vector<HostValues> block;
    std::vector<std::vector<CellId>> grid;
  };
  GridIds grid_ids(int M) const {
    GridIds ids;
    for (int L = 0; L < num_levels(); ++L) ids.block.push_back(block_values(L, kCellId));
    for (int k = 0; k <= M; ++k) {
      const auto n = grid(k);
      std::vector<int> id(std::size_t(n[0]) * n[1] * n[2], -1);
      for (int L = k; L < num_levels(); ++L)
        for_each_sample(L, k, [&](int b, int r, std::size_t o, double) {
          const CellId own = CellId(ids.block[L](b, r, 0));
          if (id[o] < 0 || (is_boundary(CellId(id[o])) && !is_boundary(own))) id[o] = own;
        });
      for_each_coarse(n, [&](std::size_t o, std::size_t parent, const int*) {
        if (id[o] < 0) id[o] = ids.grid[k - 1][parent];
      });
      ids.grid.emplace_back(id.begin(), id.end());
    }
    return ids;
  }
  // Calls fn(index, index of the cell of the next coarser grid that holds it,
  // x[3]) for every cell of an n[0] x n[1] x n[2] grid.
  template <class Fn>
  static void for_each_coarse(const std::array<int, 3>& n, Fn&& fn) {
    const std::size_t ny = n[1] / 2, nz = D == 3 ? n[2] / 2 : 1;
    std::size_t o = 0;
    for (int x = 0; x < n[0]; ++x)
      for (int y = 0; y < n[1]; ++y)
        for (int z = 0; z < n[2]; ++z, ++o) {
          const int c[3] = {x, y, z};
          fn(o, (std::size_t(x / 2) * ny + y / 2) * nz + (D == 3 ? z / 2 : 0), c);
        }
  }

  // Values v[L](block, cell, component) of every level on the uniform level-M
  // grid, from level 0 up: a cell that covers cells of this or a finer level
  // takes the mean of the fluid cells among them; one inside a coarser cell
  // takes that cell's value plus slope times offset (+- 1/4 coarse cell), with
  // the slope d1() of the coarser grid, one-sided next to a boundary.
  std::vector<double> resample(int M, const GridIds& ids, const std::vector<HostValues>& v,
                               int nc) const {
    std::vector<double> coarse, out;
    for (int k = 0; k <= M; ++k) {
      const auto n = grid(k);
      const std::size_t N = std::size_t(n[0]) * n[1] * n[2];
      out.assign(N * nc, 0.0);
      std::vector<double> part(N, 0.0);
      for (int L = k; L < num_levels(); ++L)
        for_each_sample(L, k, [&](int b, int r, std::size_t o, double wgt) {
          if (is_boundary(CellId(ids.block[L](b, r, 0))) && !is_boundary(ids.grid[k][o])) return;
          part[o] += wgt;
          for (int c = 0; c < nc; ++c) out[c * N + o] += wgt * v[L](b, r, c);
        });
      for (std::size_t o = 0; o < N; ++o)
        if (part[o] > 0.0 && part[o] != 1.0)
          for (int c = 0; c < nc; ++c) out[c * N + o] /= part[o];
      if (k > 0) {
        GridExt g;
        const auto nh = grid(k - 1);
        for (int a = 0; a < 3; ++a) g.n[a] = nh[a];
        const Kokkos::View<const double****, Kokkos::LayoutRight, Kokkos::HostSpace,
                           Kokkos::MemoryTraits<Kokkos::Unmanaged>>
            cv(coarse.data(), nc, nh[0], nh[1], nh[2]);
        const Kokkos::View<const CellId***, Kokkos::LayoutRight, Kokkos::HostSpace,
                           Kokkos::MemoryTraits<Kokkos::Unmanaged>>
            flags(ids.grid[k - 1].data(), nh[0], nh[1], nh[2]);
        for_each_coarse(n, [&](std::size_t o, std::size_t parent, const int* x) {
          if (part[o] > 0.0) return;
          const int p[3] = {x[0] / 2, x[1] / 2, D == 3 ? x[2] / 2 : 0};
          const bool fluid = !is_boundary(ids.grid[k - 1][parent]);
          for (int c = 0; c < nc; ++c) {
            double value = cv(c, p[0], p[1], p[2]);
            for (int a = 0; fluid && a < D; ++a)
              value += (x[a] % 2 ? 0.25 : -0.25) * d1(cv, c, flags, g, p[0], p[1], p[2], a);
            out[c * N + o] = value;
          }
        });
      }
      coarse = out;
    }
    return out;
  }

  LevelPost<Exec> level_post(int M, const char* what) const {
    require_built(what);
    const auto ids = std::make_shared<const GridIds>(grid_ids(M));
    LevelPostSetup p;
    p.dim = D;
    p.n = grid(M);
    p.cells_per_unit = std::ldexp(1.0, M);
    p.viscosity = (cfg_.tau - 0.5) / 3.0;
    p.viscosity_per_cell = has_viscosity();
    p.gravity = gravity_;
    for (const ScalarInfo& sc : scalars_) {
      p.diffusivity.push_back(sc.diffusivity);
      p.expansion.push_back(sc.expansion);
      p.reference.push_back(sc.reference);
    }
    for (int s = 0; s < int(scalars_.size()); ++s) {
      p.value_wall.emplace_back();
      for (int id = 0; id < kMaxBoundaryIds; ++id)
        p.value_wall.back().push_back(table_host_(id).scalar_type[s] == kScValue);
    }
    p.ids = ids->grid[M];
    for (int id = 0; id < kMaxBoundaryIds; ++id) p.types.push_back(int(table_host_(id).type));
    p.source = [this, M, ids](const std::string& name, HostField& out) {
      const bool avg = name.rfind("avg:", 0) == 0, rms = name.rfind("rms:", 0) == 0;
      if (name == "cov:velocity:velocity") {
        out = covariance(M, *ids, "velocity", "velocity");
        return true;
      }
      if (avg || rms) {
        out = average(M, *ids, name.substr(4), rms);
        return true;
      }
      const int what = field_index(name);
      if (what < 0 && what != kViscosity) return false;
      std::vector<HostValues> v;
      for (int L = 0; L < num_levels(); ++L) v.push_back(block_values(L, what));
      out.values = resample(M, *ids, v, what == 1 ? D : 1);
      if (what == 1) out.comp = {D};
      return true;
    };
    return LevelPost<Exec>(std::move(p));
  }

  // ---- time averages ---------------------------------------------------------------
  // As Averaging in solver_impl.hpp, with sums (component, block, interior
  // cell, 1) per level, so that accumulate_samples() serves both.
  using AvgView = typename LevelPost<Exec>::PostView;
  struct Averaging {
    struct LevelSums {
      AvgView work, shift, sum1, sum2;
    };
    std::vector<std::string> fields;
    std::vector<int> offset;  // first component of each field
    int nk = 0, every = 1, phase = 0;
    bool products = true, on = false;
    long long samples = 0;
    std::vector<LevelSums> levels;
  };
  Averaging avg_;

  int averaged_field(const std::string& name, const char* what) const {
    if (avg_.samples == 0)
      throw std::logic_error(std::string("lattiflow::") + what +
                             ": no samples yet (start_averaging, then run)");
    for (int k = 0; k < int(avg_.fields.size()); ++k)
      if (avg_.fields[k] == name) return k;
    throw std::invalid_argument(std::string("lattiflow::") + what + ": '" + name +
                                "' is not averaged (see start_averaging)");
  }
  void need_products(const char* what) const {
    if (!avg_.products)
      throw std::logic_error(std::string("lattiflow::") + what +
                             ": start_averaging(..., products=true) first");
  }

  void accumulate_average() {
    for (int L = 0; L < num_levels(); ++L) {
      const auto& s = avg_.levels[L];
      const ValuesView d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "lattiflow::avg_sample"),
                         levels_[L].nblocks, Shape::interior, 3);
      const AvgView work = s.work;
      for (int k = 0; k < int(avg_.fields.size()); ++k) {
        const bool pressure = avg_.fields[k] == "pressure";
        const int what = pressure ? 0 : field_index(avg_.fields[k]);
        const int off = avg_.offset[k], nc = what == 1 ? D : 1;
        values_on_device(L, what, d);
        Kokkos::parallel_for(
            "lattiflow::avg_sample", Policy(0, Shape::interior * levels_[L].nblocks),
            KOKKOS_LAMBDA(const index_t idx) {
              const int b = idx / Shape::interior, r = idx - b * Shape::interior;
              for (int c = 0; c < nc; ++c)
                work(off + c, b, r, 0) = pressure ? (d(b, r, c) - 1.0) / 3.0 : d(b, r, c);
            });
      }
      if (avg_.samples == 0) Kokkos::deep_copy(s.shift, s.work);
      accumulate_samples<Exec>(s.work, s.shift, s.sum1, s.sum2, avg_.products);
    }
    ++avg_.samples;
  }

  // advance() with a sample after every `every` steps, as in solver_impl.hpp.
  void advance_sampled(int steps) {
    if (follow_.rule.every > 0) {  // no averages with it
      advance_following(steps);
      return;
    }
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

  // Mean or rms fluctuation of an averaged field, per cell, then resampled.
  HostField average(int M, const GridIds& ids, const std::string& name, bool rms) const {
    const int k = averaged_field(name, rms ? "time_rms" : "time_average");
    if (rms) need_products("time_rms");
    const int off = avg_.offset[k], nk = avg_.nk, nc = name == "velocity" ? D : 1;
    const double inv = 1.0 / double(avg_.samples);
    std::vector<HostValues> v;
    for (int L = 0; L < num_levels(); ++L) {
      const AvgView s1 = avg_.levels[L].sum1, s2 = avg_.levels[L].sum2, sh = avg_.levels[L].shift;
      const ValuesView d("lattiflow::time_average", levels_[L].nblocks, Shape::interior, nc);
      Kokkos::parallel_for(
          "lattiflow::time_average", Policy(0, Shape::interior * levels_[L].nblocks),
          KOKKOS_LAMBDA(const index_t idx) {
            const int b = idx / Shape::interior, r = idx - b * Shape::interior;
            for (int c = 0; c < nc; ++c) {
              const double m = s1(off + c, b, r, 0) * inv;
              if (rms) {
                const double var = s2(pair_index(off + c, off + c, nk), b, r, 0) * inv - m * m;
                d(b, r, c) = Kokkos::sqrt(var > 0.0 ? var : 0.0);
              } else {
                d(b, r, c) = sh(off + c, b, r, 0) + m;
              }
            }
          });
      v.push_back(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d));
    }
    HostField out;
    out.values = resample(M, ids, v, nc);
    if (rms)  // the slopes of resample() may take a value near zero below it
      for (double& x : out.values) x = std::max(x, 0.0);
    if (name == "velocity") out.comp = {D};
    return out;
  }

  HostField covariance(int M, const GridIds& ids, const std::string& a, const std::string& b) const {
    const int ka = averaged_field(a, "time_covariance"), kb = averaged_field(b, "time_covariance");
    need_products("time_covariance");
    const int oa = avg_.offset[ka], ob = avg_.offset[kb], nk = avg_.nk;
    const int na = a == "velocity" ? D : 1, nb = b == "velocity" ? D : 1;
    const double inv = 1.0 / double(avg_.samples);
    std::vector<HostValues> v;
    for (int L = 0; L < num_levels(); ++L) {
      const AvgView s1 = avg_.levels[L].sum1, s2 = avg_.levels[L].sum2;
      const ValuesView d("lattiflow::time_covariance", levels_[L].nblocks, Shape::interior, na * nb);
      Kokkos::parallel_for(
          "lattiflow::time_covariance", Policy(0, Shape::interior * levels_[L].nblocks),
          KOKKOS_LAMBDA(const index_t idx) {
            const int blk = idx / Shape::interior, r = idx - blk * Shape::interior;
            for (int i = 0; i < na; ++i)
              for (int j = 0; j < nb; ++j)
                d(blk, r, i * nb + j) = s2(pair_index(oa + i, ob + j, nk), blk, r, 0) * inv -
                                        s1(oa + i, blk, r, 0) * inv * s1(ob + j, blk, r, 0) * inv;
          });
      v.push_back(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d));
    }
    HostField out;
    out.values = resample(M, ids, v, na * nb);
    if (a == "velocity") out.comp.push_back(D);
    if (b == "velocity") out.comp.push_back(D);
    return out;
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
      const double nu = state_viscosity(L), lv = std::ldexp(1.0, -L);
      const int ns = int(l.sc.size());
      Kokkos::Array<FView, kMaxScalars> hs;
      for (int s = 0; s < ns; ++s) hs[s] = l.sc[s].h;
      const auto ib = ibm_.field(L);
      const SrcT src = sources(L, true);  // the sponge of the last step
      const FView bc_u = l.bc_u;
      Kokkos::parallel_for(
          "lattiflow::refined_probes", Kokkos::RangePolicy<Exec>(0, c.extent(0)),
          KOKKOS_LAMBDA(const int j) {
            const int k = c(j, 0), p = c(j, 1), b = c(j, 2);
            double v[3] = {0, 0, 0};
            block_cell_values<S, SS>(g, none, f, t, sc, fx, fy, fz, nu, lv, 0, p, b, v);
            o(k, 0) = v[0];
            block_cell_values<S, SS>(g, none, f, t, sc, fx, fy, fz, nu, lv, 1, p, b, v, ib, src);
            profile_velocity(t, f, bc_u, p, b, v);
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

  // The force was changed after a step, by D in level-0 units. The stored
  // populations hold half a step of the old force, and half a step is shorter on a
  // finer level (2^-L): the new force would start earlier there, at another time
  // than on level 0. So that every level changes the force half a level-0 step
  // after the last step, as one level does, the state becomes that of the velocity
  // u - D/(2 rho) with the new force:
  //   stored populations : j* += -(D/2)(1 - 2^-L)   (level 0: unchanged)
  //   interface records  : j  += -(D/2)(1 + 2^-L),  J += -C D/(2 rho)
  // with the second moments of the new momentum.
  void start_changed_force() {
    const Buoyancy<Real> now = buoyancy();
    bool changed = now.n != state_force_.n;
    for (int a = 0; a < 3; ++a) {
      changed = changed || now.f0[a] != state_force_.f0[a] || on_any_level([a](const Level& l) {
                  return l.force.f[a].data() != l.force_state.f[a].data();
                });
      for (int s = 0; s < now.n; ++s) changed = changed || now.b[s][a] != state_force_.b[s][a];
    }
    if (!changed || num_levels() == 1) return;
    for (int L = 0; L < num_levels(); ++L) {
      const Level& l = levels_[L];
      const FView g = l.cur;
      const FlagView f = l.flags;
      const TableView t = table_;
      const ScalarsT old = scalars_for(L, true, true), sc = scalars_for(L, true);
      const SrcT src_old = sources(L, true), src = sources(L);
      const double m = std::ldexp(1.0, L);
      if (L > 0)
        Kokkos::parallel_for(
            "lattiflow::refined_changed_force", Policy(0, Shape::cells * l.nblocks),
            KOKKOS_LAMBDA(const index_t idx) {
              const int b = idx / Shape::cells, p = idx - b * Shape::cells;
              const CellId id = f(p, b);
              if (is_boundary(id)) return;
              double d[3], j[3] = {0, 0, 0}, rho = 0;  // d: D 2^-L, this level's units
              force_change(old, sc, src_old, src, p, b, d);
              for (int i = 0; i < S::Q; ++i) {
                const double gi = g(p, i, b);
                rho += gi;
                j[0] += gi * S::cx(i);
                j[1] += gi * S::cy(i);
                j[2] += gi * S::cz(i);
              }
              const double h = -0.5 * (m - 1.0) * (id >= kFirstPorousId ? double(t(id).porosity) : 1.0);
              for (int i = 0; i < S::Q; ++i)
                g(p, i, b) += Real(feq<S, double>(i, rho, (j[0] + h * d[0]) / rho,
                                                  (j[1] + h * d[1]) / rho, (j[2] + h * d[2]) / rho) -
                                   feq<S, double>(i, rho, j[0] / rho, j[1] / rho, j[2] / rho));
            });
      if (l.mom_cells.extent(0) == 0) continue;
      const MView rec = l.mom_new;
      const CellList cells = l.mom_cells;
      const int ns = int(l.sc.size());
      Kokkos::parallel_for(
          "lattiflow::refined_changed_force_records", Kokkos::RangePolicy<Exec>(0, cells.extent(0)),
          KOKKOS_LAMBDA(const int k) {
            constexpr int K = kMoments<D>, KS = kScalarMoments<D>;
            const int p = cells(k, 0), b = cells(k, 1);
            if (is_boundary(f(p, b))) return;
            double d[3];
            force_change(old, sc, src_old, src, p, b, d);
            const double rho = rec(k, 0), h = -0.5 * (m + 1.0);
            double j[3] = {0, 0, 0}, jn[3] = {0, 0, 0};
            for (int a = 0; a < D; ++a) {
              j[a] = rec(k, 1 + a);
              jn[a] = j[a] + h * d[a];
              rec(k, 1 + a) = Real(jn[a]);
              const int third = D == 2 ? 6 + a : 10 + 2 * a;  // S_abb follow c_s^2 j_a
              rec(k, third) += Real(h * d[a] / 3.0);
              if (D == 3) rec(k, third + 1) += Real(h * d[a] / 3.0);
              for (int s = 0; s < ns; ++s)
                rec(k, K + s * KS + 1 + a) -= Real(double(rec(k, K + s * KS)) * 0.5 * m * d[a] / rho);
            }
            for (int a = 0; a < D; ++a) {
              rec(k, 1 + D + a) += Real((jn[a] * jn[a] - j[a] * j[a]) / rho);  // S_aa
              for (int c = a + 1; c < D; ++c)                                  // S_xy, S_xz, S_yz
                rec(k, D + D + a + c) += Real((jn[a] * jn[c] - j[a] * j[c]) / rho);
            }
          });
    }
    Kokkos::fence();
  }
  // The change of the level's force in cell (p, b): body force, buoyancy and the
  // given force per cell, now minus those of the stored populations.
  KOKKOS_INLINE_FUNCTION static void force_change(const ScalarsT& old, const ScalarsT& now,
                                                  const SrcT& src_old, const SrcT& src, int p,
                                                  int b, double* d) {
    double before[3] = {0, 0, 0}, after[3] = {0, 0, 0};
    for (int a = 0; a < 3; ++a) {
      before[a] = old.buoy.f0[a];
      after[a] = now.buoy.f0[a];
      for (int s = 0; s < old.n_buoyant; ++s)
        before[a] += double(old.buoy.b[s][a]) * double(old.c[s](p, b));
      for (int s = 0; s < now.n_buoyant; ++s)
        after[a] += double(now.buoy.b[s][a]) * double(now.c[s](p, b));
    }
    src_old.sponge.add_field(p, b, 0, before[0], before[1], before[2]);
    src.sponge.add_field(p, b, 0, after[0], after[1], after[2]);
    for (int a = 0; a < 3; ++a) d[a] = after[a] - before[a];
  }

  // Set scalar s of level L to equilibrium with the mass flux rho u of the stored
  // flow (the velocity the outputs give), for C given per padded cell (vals) or
  // uniformly; both buffers and the stored C.
  // The present value of every scalar into its c, in every padded cell. With a source term
  // c is kept by the step, in the interior cells only: elsewhere the sum of the populations.
  void store_scalar_values(int L) {
    const Level& l = levels_[L];
    const FlagView f = l.flags;
    const TableView t = table_;
    for (int s = 0; s < int(l.sc.size()); ++s) {
      if (scalars_[s].fv) continue;  // c is the value
      const FView h = l.sc[s].h;
      const CView c = l.sc[s].c;
      const bool kept = source_on(s), fresh = time_step_ == 0;
      Kokkos::parallel_for(
          "lattiflow::refined_scalar_values", Policy(0, Shape::cells * l.nblocks),
          KOKKOS_LAMBDA(const index_t idx) {
            const int b = idx / Shape::cells, p = idx - b * Shape::cells;
            const CellId id = f(p, b);
            if (is_boundary(id)) {
              c(p, b) = t(id).scalar_value[s];
              return;
            }
            const auto in = [](int k) { return k >= 1 && k <= kB; };
            const bool interior =
                in(p % kP) && in((p / kP) % kP) && (D == 2 || in(p / (kP * kP)));
            if (kept && (fresh || interior)) return;
            double v = 0;
            for (int i = 0; i < SS::Q; ++i) v += double(h(p, i, b));
            c(p, b) = Real(v);
          });
    }
    Kokkos::fence();
  }

  void fill_scalar(int L, int s, const CView& vals, double uniform) {
    const Level& l = levels_[L];
    const FView g = l.cur, h = l.sc[s].h, h2 = l.sc[s].h_old, none;
    const CView c = l.sc[s].c;
    const FlagView f = l.flags;
    const TableView t = table_;
    const bool per_cell = vals.data() != nullptr;
    if (scalars_[s].fv) {
      if (per_cell)
        Kokkos::deep_copy(c, vals);
      else
        Kokkos::deep_copy(c, Real(uniform));
      return;
    }
    ScalarsT sc = scalars_for(L, true, true);  // the force of the stored populations
    const SrcT src = sources(L);
    SrcT out = sources(L, true);
    if (time_step_ == 0) {  // as with_start_forcing() of the uniform grid
      if (sc.buoy.n > 0) {
        sc.buoy = {}, sc.n_buoyant = 0;
        for (int a = 0; a < 3; ++a) sc.buoy.f0[a] = Real(std::ldexp(force_[a], -L));
      }
      if (any_fv())  // the force per cell without the buoyancy of finite-volume scalars
        for (int a = 0; a < 3; ++a) out.sponge.ff[a] = {l.given_state.f[a]};
    }
    const Real fx = sc.buoy.f0[0], fy = sc.buoy.f0[1], fz = sc.buoy.f0[2];
    const double nu = state_viscosity(L), lv = std::ldexp(1.0, -L), ref = scalars_[s].reference;
    const auto ib = ibm_.field(L);
    Kokkos::parallel_for(
        "lattiflow::refined_fill_scalar", Policy(0, Shape::cells * l.nblocks),
        KOKKOS_LAMBDA(const index_t idx) {
          const int b = idx / Shape::cells, p = idx - b * Shape::cells;
          double r[3], v[3];  // read before c is written: it is part of a buoyancy force
          block_cell_values<S, SS>(g, none, f, t, sc, fx, fy, fz, nu, lv, 0, p, b, r);
          block_cell_values<S, SS>(g, none, f, t, sc, fx, fy, fz, nu, lv, 1, p, b, v, ib, out);
          const double ru[3] = {r[0] * v[0], r[0] * v[1], r[0] * v[2]};
          double cv = per_cell ? double(vals(p, b)) : uniform, half = 0;
          c(p, b) = Real(cv);
          if (src.scalar.on[s])  // a source term: the populations get C + Q/2 (scalar.hpp fill_scalar)
            half = 0.5 * double(src.scalar.source(s, p, b, 0, Real(ru[0]), Real(ru[1]), Real(ru[2]),
                                                  Real(cv)));
          for (int i = 0; i < SS::Q; ++i) {
            const double cu = SS::cx(i) * ru[0] + SS::cy(i) * ru[1] + SS::cz(i) * ru[2];
            const double after = cv + half, before = cv - half;
            h(p, i, b) = Real(SS::w(i) * (after + (after - ref) * cu / SS::cs2));
            h2(p, i, b) = Real(SS::w(i) * (before + (before - ref) * cu / SS::cs2));  // before the collision (init_scalar_moments())
          }
        });
    Kokkos::fence();
  }

  // The value C of scalar s in every padded cell of level L from its stored
  // populations: sum_i h*_i, with a source term C + Q/2 = sum_i h*_i solved for C
  // (fields.hpp scalar_from_populations).
  void scalar_from_populations(int L, int s) {
    const Level& l = levels_[L];
    const FView g = l.cur, h = l.sc[s].h, none;
    const CView c = l.sc[s].c;
    const FlagView f = l.flags;
    const TableView t = table_;
    const ScalarsT sc = scalars_for(L, true, true);  // the force of the stored populations
    const SrcT src = sources(L), out = sources(L, true);
    const Real fx = sc.buoy.f0[0], fy = sc.buoy.f0[1], fz = sc.buoy.f0[2];
    const double nu = state_viscosity(L), lv = std::ldexp(1.0, -L);
    const auto ib = ibm_.field(L);
    Kokkos::parallel_for(
        "lattiflow::refined_scalar_from_populations", Policy(0, Shape::cells * l.nblocks),
        KOKKOS_LAMBDA(const index_t idx) {
          const int b = idx / Shape::cells, p = idx - b * Shape::cells;
          Real m = 0;
          for (int i = 0; i < SS::Q; ++i) m += h(p, i, b);
          if (src.scalar.on[s] && !is_boundary(f(p, b))) {
            double r[3], v[3];
            block_cell_values<S, SS>(g, none, f, t, sc, fx, fy, fz, nu, lv, 0, p, b, r);
            block_cell_values<S, SS>(g, none, f, t, sc, fx, fy, fz, nu, lv, 1, p, b, v, ib, out);
            m = src.scalar.value_post(s, p, b, 0, Real(r[0] * v[0]), Real(r[0] * v[1]),
                                      Real(r[0] * v[2]), m);
          }
          c(p, b) = m;
        });
    Kokkos::fence();
  }

  // The rate of the reaction of scalar s, per step of level L, at the stored values.
  CView reaction_rate(int L, int s) const {
    const Level& l = levels_[L];
    const ReactionsT react{pack_reactions<Real>(scalars_), places(L)};
    const CView out("lattiflow::refined_reaction", Shape::cells, l.nblocks);
    const FlagView f = l.flags;
    Kokkos::Array<CView, kMaxScalars> c;
    for (int k = 0; k < int(l.sc.size()); ++k) c[k] = l.sc[k].c;
    Kokkos::parallel_for(
        "lattiflow::refined_reaction_rate", Policy(0, Shape::cells * l.nblocks), KOKKOS_LAMBDA(const index_t idx) {
          const int b = idx / Shape::cells, p = idx - b * Shape::cells;
          if (!is_boundary(f(p, b))) out(p, b) = react.rate(s, p, b, [&](int k) { return c[k](p, b); });
        });
    return out;
  }
  // Runs change(), which alters values or reactions of the scalars, and keeps the stored populations at
  // sum_i h*_i = C + Q/2 with the reaction part of Q, and those before the collision at C - Q/2. change()
  // has filled the populations of scalar `fresh` anew, without a reaction (kNoScalar: of none, kAllScalars).
  static constexpr int kNoScalar = -1, kAllScalars = -2;
  template <class Change>
  void with_reactions(int fresh, const Change& change) {
    const int n = int(levels_[0].sc.size());
    std::vector<std::array<CView, kMaxScalars>> before(num_levels());
    for (int L = 0; L < num_levels(); ++L)
      for (int s = 0; s < n; ++s)
        if (!scalars_[s].reaction.op.empty() && s != fresh && fresh != kAllScalars) before[L][s] = reaction_rate(L, s);
    change();
    bool start[kMaxScalars] = {};  // h_old has changed too: new interface records
    for (int L = 0; L < num_levels(); ++L)
      for (int s = 0; s < n; ++s) {
        const CView after = scalars_[s].reaction.op.empty() ? CView() : reaction_rate(L, s);
        if (before[L][s].data() == nullptr && after.data() == nullptr) continue;
        const bool both = s == fresh || fresh == kAllScalars || time_step_ == 0;
        shift_reaction(L, s, before[L][s], after, both);
        start[s] = start[s] || both;
      }
    for (int s = 0; s < n; ++s)
      if (start[s]) init_scalar_moments(s);
  }
  // h* += (after - before) / 2 in equilibrium, for rates per cell (empty: none); both: h_old, before the
  // collision, loses it.
  void shift_reaction(int L, int s, const CView& before, const CView& after, bool both) {
    const Level& l = levels_[L];
    const FView g = l.cur, h = l.sc[s].h, h2 = l.sc[s].h_old, none;
    const FlagView f = l.flags;
    const TableView t = table_;
    const ScalarsT sc = scalars_for(L, true, true);  // the force of the stored populations
    const SrcT out = sources(L, true);
    const Real fx = sc.buoy.f0[0], fy = sc.buoy.f0[1], fz = sc.buoy.f0[2];
    const double nu = state_viscosity(L), lv = std::ldexp(1.0, -L);
    const auto ib = ibm_.field(L);
    Kokkos::parallel_for(
        "lattiflow::refined_shift_reaction", Policy(0, Shape::cells * l.nblocks), KOKKOS_LAMBDA(const index_t idx) {
          const int b = idx / Shape::cells, p = idx - b * Shape::cells;
          if (is_boundary(f(p, b))) return;
          double r[3], v[3];
          block_cell_values<S, SS>(g, none, f, t, sc, fx, fy, fz, nu, lv, 0, p, b, r);
          block_cell_values<S, SS>(g, none, f, t, sc, fx, fy, fz, nu, lv, 1, p, b, v, ib, out);
          const Real jx = Real(r[0] * v[0]), jy = Real(r[0] * v[1]), jz = Real(r[0] * v[2]);
          Real d = 0;
          if (after.data() != nullptr) d += after(p, b);
          if (before.data() != nullptr) d -= before(p, b);
          d *= Real(0.5);
          LATTIFLOW_UNROLL
          for (int i = 0; i < SS::Q; ++i) {
            const Real e = scalar_feq<SS>(i, d, jx, jy, jz);
            h(p, i, b) += e;
            if (both) h2(p, i, b) -= e;
          }
        });
    Kokkos::fence();
  }

  // The stored populations of a scalar with a source term hold sum_i h*_i =
  // C + Q/2. When its source changes from `before` to `after` they are shifted
  // by (Q_after - Q_before) / 2, so that the value C (kept in c) does not jump
  // (fields.hpp shift_scalar_source). Every padded cell, like fill_scalar().
  void shift_source(int L, int s, const SrcT& before, const SrcT& after) {
    if (scalars_[s].fv || (!before.scalar.on[s] && !after.scalar.on[s])) return;
    const Level& l = levels_[L];
    const FView g = l.cur, h = l.sc[s].h, none;
    const CView c = l.sc[s].c;
    const FlagView f = l.flags;
    const TableView t = table_;
    const ScalarsT sc = scalars_for(L, true, true);  // the force of the stored populations
    const SrcT out = sources(L, true);
    const Real fx = sc.buoy.f0[0], fy = sc.buoy.f0[1], fz = sc.buoy.f0[2];
    const double nu = state_viscosity(L), lv = std::ldexp(1.0, -L);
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
  double state_tau_ = 0.0;  // tau of level 0 of that step, for the drag of porous cells
  // Uniform target velocity of the sponge (set_sponge), now and with the
  // stored populations (see Level::sponge_state).
  double sponge_u_[3] = {0.0, 0.0, 0.0}, sponge_u_state_[3] = {0.0, 0.0, 0.0};
  // The force per cell and the sponge layer (or the Brinkman field, as its rate) as they were given,
  // for the cells of new blocks (refined_rebuild.hpp); empty functions: none.
  VectorFn force_fn_, force_fn_state_;  // given for the steps to come; the one of the state
  std::vector<Formula> force_formula_;  // set_body_force_formula: one per component, or empty
  bool force_known_ = false;            // Level::prev holds the values of the last step
  Formula viscosity_formula_;           // set_viscosity, its limits (level-0 units), and
  double nu_lowest_ = 0.0, nu_highest_ = 0.0;
  bool nu_fixed_ = false;               // it reads the position alone
  bool shear_known_ = false;            // Level::shear is that of the last step
  bool formula_state_ = false;          // the force of the state has a formula
  std::function<void()> restart_;       // sets the initial flow again (start_again()), until the first step
  RefinedSponge sponge_fn_;
  VectorFn rotation_fn_;  // set_rotation_profile()
  double sponge_w_[6] = {1.0, 1.0, 1.0, 0.0, 0.0, 0.0}, sponge_w_state_[6] = {1.0, 1.0, 1.0, 0.0, 0.0, 0.0};
  bool brinkman_ = false;  // Level::sponge holds a Brinkman field (set_brinkman)
  RefinedIbm<S, Exec, Real, B> ibm_;  // immersed bodies (refined_ibm.hpp)
  std::vector<WallBody> wall_bodies_;  // resting bodies with an interpolated wall (refined_links.hpp)
  mutable std::map<std::pair<int, int>, WallRaster> wall_rasters_;  // (body, level), during build()
  std::array<double, 3> gravity_{0.0, 0.0, 0.0};
  std::vector<ScalarInfo> scalars_;
  static constexpr int kFvMaxLevelWindow = 4;
  Weno fv_;                 // finite-volume scalars
  FvBuoyancy fv_force_b_, fv_state_b_;  // coefficients in Level::force / force_state
  std::vector<double> sponge_max_;  // largest rate of the sponge layers per level and its step
  bool fv_porous_ = false;   // porous zones, which they do not support
  long long time_step_ = 0;
  long long set_at_ = 0;  // time step of the last mark_state(), for rebuild()
  // The memory of the blocks that rebuild() made (none after build() alone): the tables of the
  // present blocks and room for the next ones, in turn; the records; work arrays; and per level
  // two population arrays with room for more blocks.
  struct Kept {
    Store<Exec> tables[2], records, work;
    int turn = 0;
    std::vector<std::array<FView, 2>> room;
    std::vector<std::array<FView, 2>> scalars;  // the same for lattice scalar s of level L, at L * kMaxScalars + s
    PhaseRoom phase;  // two fluids
  };
  Kept kept_;
  // The interior cell ids of the blocks that rebuild() met; none where all are fluid.
  std::map<BlockKey, std::vector<CellId>> block_ids_;
  // set_adaptive_refinement(): the rule (every = 0: none), the blocks that stay, the regions that are
  // not split, which axes the flow crosses from one end to the other, and the memory of find_boxes().
  using BoxView = Kokkos::View<float***, Kokkos::LayoutLeft, DeviceT>;
  struct Follow {
    AdaptiveRefinement rule;
    std::vector<BlockKey> base;
    std::set<BlockKey> whole;
    std::array<bool, 3> wraps{false, false, false};
    BoxView box;
    typename BoxView::host_mirror_type host;
    AdaptiveReport report;
  };
  Follow follow_;
  // Two fluids: their properties in level-0 units, no step since set_phase(), and the light fluid
  // (sum of 1 - phi, in cells of the finest level): all at the start, the part in the coarser blocks.
  // last, table: what the last step (or set_phase()) used. The outputs are computed again from the
  // populations before this step, so a call between two steps must not change them.
  struct PhaseInputs {
    PhaseField fluids;
    std::array<double, 3> gravity{0.0, 0.0, 0.0}, force{0.0, 0.0, 0.0};
  };
  struct TwoFluids {
    PhaseField fluids;
    bool on = false, fresh = true;
    double light = 0.0, coarse = 0.0;
    PhaseInputs last;
    TableView table;        // the boundary conditions
    bool new_table = true;  // update_boundary() since
  } two_;
  double updates_ = 0.0;  // cell updates of this run(), for last_mlups()
  double last_seconds_ = 0.0, last_mlups_ = 0.0;
  std::map<std::pair<int, int>, ValuesView> out_;  // device_density() etc.: (what, level)
};

// Factory for one lattice, precision and block size: picks the device.
// Instantiated once per combination in a unit generated from
// src/refined_instance.cpp.in; src/refined_factory.hpp picks the combination.
template <class Stencil, class Real, int B>
std::unique_ptr<RefinedSolver> make_refined_for(const Config& cfg, Device device) {
  if (device == Device::GPU) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    return std::make_unique<RefinedKokkosSolver<Stencil, Kokkos::DefaultExecutionSpace, Real, B>>(
        cfg, Device::GPU);
#else
    throw std::runtime_error(
        "lattiflow: device=GPU was requested, but this build of LattiFlow has no GPU support "
        "(its Kokkos has no CUDA, HIP or SYCL backend). Use device=CPU or Auto, or build LattiFlow "
        "with a GPU backend: see \"Installation\" in the readme.");
#endif
  }
  return std::make_unique<RefinedKokkosSolver<Stencil, Kokkos::DefaultHostExecutionSpace, Real, B>>(
      cfg, Device::CPU);
}

}  // namespace lattiflow::detail