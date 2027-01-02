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
//   refined_ice.hpp      ice that melts and freezes; refined_ice_follow.hpp: blocks that follow its surface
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
#include "lattiflow/detail/cell/flat_ice.hpp"
#include "lattiflow/detail/cell/ice.hpp"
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
#include "lattiflow/detail/particles.hpp"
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
  using Shape = BlockShape<D, B, Real>;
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
    use_new_porous();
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
    std::size_t blocks = 0, fv = 0, bounded = 0, finer = 0;
    bool eddy = false;  // eddy diffusivity of a finite-volume scalar
    for (const auto& l : levels_) blocks += std::size_t(l.nblocks);
    for (const auto& s : scalars_) fv += s.fv;
    for (const auto& s : scalars_) bounded += s.bounded();
    for (const auto& s : scalars_) finer += s.finer > 1;
    for (const auto& s : scalars_) eddy = eddy || (s.fv && s.prandtl > 0.0);
    const std::size_t lattice = (scalars_.size() - fv) * (2 * SS::Q + 1) + fv;  // values per cell
    const std::size_t ids = has_boundaries_ ? 2 : 1;
    const std::size_t two = two_.on && !levels_.empty() ? levels_.back().nblocks : 0;  // two fluids
    const std::size_t phase = phase_volumes() ? kPhaseKept + 2 : 2 * S::Q + 1;
    return two * Shape::cells * phase * sizeof(Real) +
           blocks * (Shape::cells * (2 * S::Q * sizeof(Real) + ids + lattice * sizeof(Real)) +
                     (fv > 0 ? Weno::bytes_per_block(int(fv), int(bounded), eddy) : 0) + finer_bytes(int(finer)));
  }

  // ---- setup ---------------------------------------------------------------
  CellId add_boundary(const Boundary& b) override;

  void update_boundary(CellId id, const Boundary& b) override;

  void set_boundary_profile(CellId id, const VectorFn& u) override;

  CellId add_porous(const PorousZone& z) override;

  void update_porous(CellId id, const PorousZone& z) override;

  // A porous zone that no cell holds yet becomes a porous shape that moves (a body without
  // markers on one level, refined_porous_motion.hpp).
  void move_porous(CellId id, const PorousCoverage& cover, const GeometryOptions& o) override;
  void set_porous_coverage(CellId id, const PorousCoverage& cover) override {
    ibm_.set_coverage(id, PorousCoverageGrid{cover.n, cover.spacing, cover.origin, cover.centre, cover.values});
  }

  void build(const GeometryFn& geometry, const Refinement& refinement) override;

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

  // Two fluids (phase field): refined_phase.hpp, compiled in units of their own.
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
  static constexpr int kPhaseKept = 2 * S::dim;
  bool phase_volumes() const { return two_.fluids.scheme == ScalarScheme::Weno5; }
  int phase_values_kept() const { return phase_volumes() ? kPhaseKept : S::Q; }  // of h per cell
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
  // The boxes of the finest level around the places where phi changes from 0 to 1.
  std::vector<RefineBox> surface_boxes(const ScalarFn& phi, double margin) const;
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

  void set_uniform(double rho, double ux, double uy, double uz) override;

  void set_fields(const ScalarFn& rho, const VectorFn& u) override;

  // ---- full state ----------------------------------------------------------
  // On the uniform grid of the finest level M: the stored populations f* (or h*)
  // of the cell that owns each cell, not rescaled between levels.
  std::vector<double> populations(int which) const override;

  // Every padded cell gets the mean over the cells of the finest grid that it
  // covers (halo cells too: the interface records are pulled from them).
  void set_populations(const std::vector<double>& values, int which) override;

  // The rows of mom_new that belong to fluid cells, with their cells on the
  // grid of the level (the records of boundary cells never change).
  std::vector<std::array<int, 3>> interface_cells(int level) const override;

  std::vector<double> interface_records(int level) const override;

  void set_interface_records(int level, const std::vector<double>& values) override;

  void set_tau(double tau_0) override;

  void set_scalar_diffusivity(int s, double diffusivity) override;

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
                 double uz0);
  void fill_levels(const std::vector<StateView>& cells, double rho0, double ux0, double uy0,
                   double uz0);

  void set_body_force(double fx, double fy, double fz) override {
    force_ = {fx, fy, D == 3 ? fz : 0.0};
  }

  void set_body_force_field(const VectorFn& fn) override;
  void set_body_force_formula(const std::vector<Formula>& force) override;

  // ---- immersed bodies (refined_ibm.hpp) ------------------------------------
  CellId add_geometry(const Mesh& mesh, const GeometryOptions& o) override;

  CellId add_geometry(const Polygon& poly, const GeometryOptions& o) override;

  void mark_opening(CellId id, const Opening& opening) override;

  // An IBM body: the force sums of its level (refined_ibm.hpp). A boundary id
  // of the geometry: momentum exchange over its links on every level
  // (refined_force.hpp), from the populations at the end of the last level-0
  // step. A level-L link carries 2^(-dim L) of the mass of a level-0 link,
  // 2^L times per level-0 step: factor 2^(-(dim - 1) L) to level-0 units.
  std::array<double, 6> boundary_force(CellId id, std::array<double, 3> centre) const override;
  double boundary_flow(CellId id) const override;
  double scalar_flux(CellId id, int s) override;
  // The drag that the medium of porous zone `id` took from the fluid at the end of the last
  // level-0 step and its moment about `centre`: the cells of every level with their volume
  // (refined_porous_force.hpp), in level-0 units.
  std::array<double, 6> porous_force(CellId id, std::array<double, 3> centre) const;
  std::array<double, 7> link_sums(CellId id, std::array<double, 3> centre, const char* call) const;
  void set_body_motion(CellId id, std::array<double, 3> velocity,
                       std::array<double, 3> angular_velocity) override {
    ibm_.set_motion(id, velocity, angular_velocity);
  }
  int add_particles(const std::vector<double>& start, double diameter, double density) override;
  std::array<double, 2> particle_limits(int id) const override { return tracers_.limits(id, tracer_viscosity()); }
  std::vector<double> particle_positions(int id) const override { return tracers_.positions(id); }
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
    return add_scalar(diffusivity, ScalarScheme::Lattice, 0.0, 1);
  }
  int add_scalar(double diffusivity, ScalarScheme scheme, double turbulent_prandtl, int finer) override;
  int scalar_finer(int s) const override { return info(s, "scalar_finer").finer; }
  std::vector<double> finer_scalar(int M, int s) const override;

  void set_scalar_bounds(int s, double lower, double upper) override;

  int num_scalars() const override { return int(scalars_.size()); }
  double scalar_diffusivity(int s) const override {
    return info(s, "scalar_diffusivity").diffusivity;
  }

  void set_scalar_uniform(double value, int s) override;

  void add_ice(const Ice& ice, const ScalarFn& share) override;
  std::vector<double> liquid_fraction(int level) const override;
  void add_ice(const Ice& ice, CellId wall) override;  // flat ice (refined_flat_ice.hpp)
  std::vector<double> melting_rate(CellId wall, int level) override;
  double ice_needles() const override;

  void set_scalar(const ScalarFn& fn, int s) override;

  std::vector<double> scalar(int M, int s) const override {
    no_two_fluids("scalar");
    info(s, "scalar");
    return sample(M, 2 + s);
  }

  double total_scalar(int s) const override;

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
  void set_scalar_source(int s, const RefinedScalarSource& src) override;
  void set_scalar_source_rate(int s, double rate) override;

  void set_scalar_source_formula(int s, const Formula& source) override;

  void set_reaction(int s, const Formula& reaction) override;

  void set_viscosity(const Formula& nu, double lowest, double highest) override;
  std::vector<double> viscosity_field(int M) const override { return sample(M, kViscosity); }
  long long viscosity_limited() const override;

  void set_buoyancy_field(int s, const VectorFn& b, double reference) override;

  // Brinkman drag -alpha rho u: the force of a sponge layer with target velocity
  // zero that relaxes no scalar, so it is stored as one (Level::sponge).
  void set_brinkman(const ScalarFn& alpha) override;

  std::vector<double> brinkman(int M) const override;

  void set_sponge(const RefinedSponge& sp) override;

  static bool plain_sponge(const std::array<double, 3>& d, const std::array<double, 3>& r) {
    return d[0] == 1.0 && d[1] == 1.0 && d[2] == 1.0 && r[0] == 0.0 && r[1] == 0.0 && r[2] == 0.0;
  }

  void set_rotation_profile(const VectorFn& f) override;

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
  void rotation_target(Level& l);

  // ---- time stepping -----------------------------------------------------
  void run(int steps) override {
    require_built("run");
    if (steps < 0) throw std::invalid_argument("lattiflow::run: steps must be >= 0");
    Kokkos::fence();
    updates_ = 0.0;
    const FlushDenormals flush(kOnCpu<Exec>);
    const SteadyTimer timer;
    advance_sampled(steps);
    Kokkos::fence();
    finish_run(steps, timer.seconds());
  }

  long long time_step() const override { return time_step_; }

  // ---- checkpoint and restart (checkpoint.hpp, docs/algorithms/checkpoint.md) --
  // Arrays in the order of the views (the same on every device).
  void check_checkpoint() const override;

  void save_checkpoint(const std::string& path) const override;

  void load_checkpoint(const std::string& path) override;

  // ---- zero-copy views and probes ------------------------------------------
  DeviceArray device_populations(int level, int field) override;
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
                            int level) const override;

  std::vector<double> run_probes(int steps, const std::vector<std::array<int, 3>>& cells,
                                 int level, int every) override;

  // ---- results -------------------------------------------------------------
  std::vector<double> density(int level) const override { return sample(level, 0); }
  std::vector<double> velocity(int level) const override { return sample(level, 1); }

  std::vector<int> level_map(int level) const override;

  double total_mass() const override;

  // ---- post-processing (refined_post.hpp, docs/algorithms/refined_output.md) ----
  FieldData derived(const std::string& quantity, int M, const FieldRef& field,
                    const PostOptions& o) const override;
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
  void start_averaging(const std::vector<std::string>& fields, int every, bool products) override;
  void stop_averaging() override { avg_.on = false; }
  void reset_averaging() override;
  long long averaging_samples() const override { return avg_.samples; }
  FieldData time_covariance(const std::string& a, const std::string& b, int M) const override;

  double last_run_seconds() const override { return last_seconds_; }
  double last_mlups() const override { return last_mlups_; }

 public:  // CUDA: types in the signature of a function with a kernel must be public
  struct Level {
    int nblocks = 0;
    std::vector<std::array<int, 3>> coords;  // block coordinates at this level
    LeftOut solid;                           // blocks of solid cells that are not made
    // fn(block coordinates, block) for every place of this level, also those left out.
    template <class Fn>
    void for_each_place(Fn&& fn) const {
      for (int b = 0; b < nblocks; ++b) fn(coords[b], b);
      for (const auto& c : solid.places) fn(c, solid.block);
    }
    FView cur, old;                          // populations at t and (after a step) t - dt
    FlagView flags;
    FlagView inner_ids;  // flags, the cells beside a boundary marked as boundary cells
    IndexList near_cells;  // the list of these cells (step_cells() in step_cells.hpp)
    CellValues<Real, DeviceT> jump;  // porous_jump(); the list of its cells:
    bool jump_known = false;         // false for new cell ids
    Kokkos::View<PorousSide<Real>*, DeviceT> porous_sides;  // of these cells
    mutable CellValues<Real, DeviceT> wall_phi;  // the same for wall_phase(), on the finest level
    mutable bool wall_phi_known = false;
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
    AreaFlux<Real, DeviceT> area_flux;  // find_area_flux()
    std::vector<FlatIce<DeviceT>> flat_ice;  // find_flat_ice()
    FView bc_u;  // (padded cell, a, block): inlet profile velocities, or empty
    struct Scalar {
      FView h, h_old;  // populations h_i (cell, i, block), like cur / old
      CView c;         // C per cell, written every step (buoyancy, output)
      CView q;         // per-cell source of this level (times 2^-L), or empty
      CView q_react;   // finite-volume scalar with a reaction: its rate in the window, with q
      CView q_wall;    // finite-volume scalar beside a wall with flux_by_area: that, with q or q_react
      CView tf;        // per-cell sponge target, or empty
      CView b[3];      // set_buoyancy_field, level-0 values, or empty
      CView finer_q, finer_tf;  // q and tf on the finer cells of the scalar (finer_copy())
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
    CView finer_sig;  // sponge.sig on the finer cells of scalars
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
    // fluid of every block (0 light, 1 heavy) on the others. With phase_volumes(), the phase moved by
    // finite volumes, h holds no populations but, in place of i, PhaseCellOut::sharp and u of the last
    // step (kPhaseKept values); phi_next is the room for the next phi.
    struct Phase {
      FView h, h_old;
      CView phi, phi_next;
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
    int finer = 1;        // on cells so many times finer (refined_fine_scalar.hpp)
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
  bool source_on(int s) const;
  // The value of scalar s is kept in Level::Scalar::c.
  bool kept(int s) const { return scalars_[s].fv || is_ice(s) || source_on(s); }
  // A force on the fluid: the body force, immersed bodies (IBM) or the drag of a porous zone.
  bool any_force() const {
    return force_[0] != 0.0 || force_[1] != 0.0 || force_[2] != 0.0 || ibm_.active() ||
           next_porous_ > kFirstPorousId;
  }
  bool sources_on() const;
  // A free-slip boundary has a stress (Boundary::stress).
  bool any_stress() const;
  // A rotation that differs from plane to plane of z is set (set_rotation_profile).
  bool rotation_on() const {
    return on_any_level([](const Level& l) { return l.sponge.rot[0].data() != nullptr; });
  }
  // The kernels of an ocean surface layer are needed (BlockSources with Planes): those of the
  // sources, with the stress of a free-slip face and the rotation per plane. Only they have the
  // rule for the surface of a porous zone too.
  using SrcPlanesT = BlockSources<Real, CView, true>;
  bool planes_on() const { return any_stress() || rotation_on() || next_porous_ > kFirstPorousId; }
  SrcPlanesT plane_sources(int L, bool output = false) const;

  // The kernels with the reactions of the scalars (set_reaction). They have all terms, so a run with a
  // viscosity per cell takes them too.

 public:  // named in the kernel units (refined_advance.cpp.in)
  using ViscosityT = ViscosityModel<Real, BlockField<CView>>;
  bool all_terms() const { return reactions_on() || has_viscosity(); }
  using ReactionsT = BlockReactions<Real, CView, BlockPlaces<D, B, Real, WhereView>>;
  using SrcReactT = BlockSources<Real, CView, true, ReactionsT>;

 private:
  // A reaction of a lattice scalar, which its kernel solves; those of finite-volume scalars: fv_react().
  bool reacts(int s) const { return !scalars_[s].fv && !scalars_[s].reaction.op.empty(); }
  bool reactions_on() const {
    for (int s = 0; s < int(scalars_.size()); ++s)
      if (reacts(s)) return true;
    return false;
  }
  SrcReactT reaction_sources(int L, bool output = false) const;
  // Calls fn with the sources of level L in the type of the kernels that this run needs.
  template <class Fn>
  void with_sources(int L, const Fn& fn) const;

  // The force per cell, the sponge and the scalar sources of level L as the
  // kernels see them: times 2^-L. `output`: with the force and the sponge that
  // go with the stored populations (force_state, sponge_state) instead of those
  // set now.
  SrcT sources(int L, bool output = false) const;

  // The sponge and the force per cell of the stored populations are those set
  // now (after a reset, a step or load_checkpoint).
  void sync_sponge_state();

  // Positions (level-0 units) of every padded cell of level L, halo positions
  // wrapped into the domain: x, y, z of cell p of block b at b * Shape::cells + p.
  void cell_centres(int L, std::vector<double>& x, std::vector<double>& y,
                    std::vector<double>& z) const;
  // fn at the cell centres of every level: [L][b * Shape::cells + p].
  std::vector<std::vector<double>> eval_cells(const ScalarFn& fn) const;
  // The same for a function with 3 values per point; they must be finite.
  std::vector<std::vector<double>> vector_cells(const VectorFn& fn, const char* what) const;
  // Host values (see eval_cells; every `stride`-th from `first`), times
  // `scale`, as a per-cell field of level L.
  CView to_cells(int L, const std::vector<double>& v, double scale, const char* label,
                 int first = 0, int stride = 1) const;
  static bool any_nonzero(const std::vector<std::vector<double>>& v);

  const ScalarInfo& info(int s, const char* what) const;

  // ---- formulas (refined_formula.hpp) -------------------------------------------
  using Places = BlockPlaces<D, B, Real, WhereView>;
  Places places(int L) const { return places(levels_[L], L); }
  Places places(const Level& l, int L) const;
  // every: all padded cells; else the interior cells and the halo cells that face another level.
  template <class Kernel>
  void visit_cells(const char* name, const Level& l, bool every, const Kernel& k) const;
  bool any_buoyancy_field() const {
    return std::any_of(scalars_.begin(), scalars_.end(), [](const ScalarInfo& s) { return bool(s.buoyancy); });
  }
  bool has_force_formula() const { return !force_formula_.empty() || any_buoyancy_field(); }
  // As in KokkosSolver: the formula of the force or a buoyancy field reads scalar s; the force changes with
  // the velocity or a lattice scalar; within a window of level L, the force of its first step still holds.
  bool force_reads(int s) const {
    return bool(scalars_[s].buoyancy) || std::any_of(force_formula_.begin(), force_formula_.end(),
                                                     [s](const Formula& f) { return formula_names(f, s); });
  }
  bool force_reads_flow() const {
    if (formula_has(force_formula_, Formula::VelocityX, Formula::VelocityZ)) return true;
    for (int s = 0; s < int(scalars_.size()); ++s)
      if (!scalars_[s].fv && force_reads(s)) return true;
    return false;
  }
  bool force_stays(int L) const {
    return any_fv() && fv_.levels[L].done != 0 && !force_reads_flow() &&
           !formula_has(force_formula_, Formula::Time, Formula::Time);
  }
  typename Level::ForceField& given_force(Level& l) { return any_fv() ? l.given : l.force; }
  // set() changes the formula or the buoyancy fields. New arrays: the state keeps those of its own force.
  template <class Set>
  void change_force(const Set& set);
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
    for (int L = 0; L < num_levels(); ++L) {
      if (any_fv()) fv_ahead(L, 0.0);
      update_force(L, time, true);
    }
    force_known_ = true;
  }
  // The force of level L for its step that ends at `time` (level-0 steps); fill_halos() has run.
  void update_force(int L, double time, bool every = false) {
    if (formula_has(force_formula_, Formula::Time, Formula::Time)) fill_force<double>(L, time, every);
    else fill_force<Real>(L, time, every);
  }
  template <class T>
  ForceValue<T> force_value(double time, int n) const;
  template <class T>
  void fill_force(int L, double time, bool every);
  // ---- viscosity per cell (formula/viscosity.hpp) --------------------------------------------------
  static constexpr int kViscosity = -2;  // `what` of values_on_device()
  static constexpr int kWater = -3;      // the same: the share of water (add_ice)
  static constexpr int kMelting = -10;   // the same, less an id: the melting rate of the flat ice there
  bool has_viscosity() const { return !viscosity_formula_.op.empty(); }
  // Columns of the records: with a viscosity per cell the last one holds that of the last collision.
  int record_width() const { return kRecord<D> + (has_viscosity() ? 1 : 0); }
  void check_viscosity_support(const char* what) const;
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
  void store_viscosity(int L, const MView& out) const;
  void resize_records(Level& l) const;
  // The shear rate of the velocity field, for the first step from a new state. Between two steps mom_old is
  // not read, and the halo cells are filled before they are.
  void start_shear();
  // Defined in refined_advance.hpp, compiled in units of their own.
  template <class Model, class Src>
  void start_shear(int L, const Model& model, const Src& src);
  // For the outputs before the first step, which computes it again.
  void know_shear() const {
    if (levels_[0].shear.data() != nullptr && !shear_known_)
      const_cast<RefinedKokkosSolver*>(this)->start_shear();
  }

 public:  // CUDA lambdas need a public enclosing function
  // What the walls give to the scalars (cell/wall_flux.hpp), as in solver_impl.hpp, for level L: that of a lattice
  // scalar in the step that starts from the populations h, without flux_by_area; the cells beside the walls with
  // flux_by_area of all levels, and what they get, added to h or to the source q; its sum.
  double lattice_wall_flux(int L, CellId id, int s, const FView& h) const;
  void find_area_flux();
  void add_area_flux(int L, int s, const FView& h, const CView& q) const;
  double area_flux_sum(int L, CellId id, int s) const;
  // Flat ice, as in solver_impl.hpp, for level L (refined_flat_ice.hpp).
  void check_flat_ice(const char* call) const;
  void find_flat_ice();
  bool flat_ice_gives(int s) const {
    return std::any_of(flat_ice_.begin(), flat_ice_.end(), [&](const auto& w) { return w.ice.salt == s; });
  }
  auto flat_ice_cell(int L, const FlatIce<DeviceT>& w) const;
  void flat_ice_salt(int L, int s, const CView& q) const;
  double flat_ice_flux(int L, CellId id, int s, bool now) const;
  double last_flux(int L, CellId id, int s) const {  // of a lattice scalar, in the last step of the level
    return lattice_wall_flux(L, id, s, levels_[L].sc[s].h_old) + area_flux_sum(L, id, s) + flat_ice_flux(L, id, s, false);
  }
  double mean_flux(int L, CellId id, int s) const {  // of the last and the next step of the level
    return 0.5 * (last_flux(L, id, s) + lattice_wall_flux(L, id, s, levels_[L].sc[s].h) + area_flux_sum(L, id, s) + flat_ice_flux(L, id, s, true));
  }
  // The last window of a run, m steps of level 0. The step before it, if no run has kept it: on a finer level about its mean.
  void start_fluxes(int m) {
    fluxes_.start(m, time_step_ + m, fluxes_.ran == time_step_, [&](const FluxRecord::Entry& e) {
      double sum = last_flux(0, e.id, e.s);
      for (int L = 1; L < num_levels(); ++L) sum += std::ldexp(mean_flux(L, e.id, e.s), -(D - 1) * L);
      return sum;
    });
  }
  void forget_fluxes() {  // after new values of a scalar: no step has used them
    fluxes_.forget();
    for (Level& l : levels_)
      for (auto& w : l.flat_ice) w.steps = 0;
  }
  void melting_values(int L, CellId id, const ValuesView& d) const;
  // The viscosity of the interior cells of level L now, in units of level 0.
  void viscosity_values(int L, const ValuesView& d) const;

 private:
  // The sources of level L from their formulas at `time`.
  void fill_sources(int L, double time, bool every = true) { fill_sources(levels_[L], L, time, every); }
  void fill_sources(const Level& l, int L, double time, bool every = true);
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
  Buoyancy<Real> buoyancy() const;

  // The scalars of level L as the kernels see them; `current` selects the
  // populations at the current time (h) as input, else the previous (h_old).
  // `output`: with the force that goes with the stored populations
  // (state_force_) instead of the force set now.
  ScalarsT scalars_for(int L, bool current, bool output = false) const;

  void alloc_scalar(int s);
  // Values of fn at every padded cell of every level (halo positions wrapped into the domain).
  std::vector<std::vector<double>> padded_values(const ScalarFn& fn, const std::array<double, 3>& shift = {}) const;

  // Interface moments of every level at the current time (after a reset): from the
  // old buffers, as after a step. The current ones hold the force and the sources of
  // the last collision already, and these differ between the levels.
  void init_moments();

  // Rows of the records of `level` that belong to fluid cells.
  std::vector<int> fluid_records(int level) const;

  // Interface moments of scalar s alone, old and new, after set_scalar. The
  // records of the flow and of the other scalars stay those of the last step.
  void init_scalar_moments(int s);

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

  int built_level(int level, const char* what) const;

  // ---- zero-copy views and probes (helpers) ------------------------------------
  DeviceArray array_at(void* data, int bits) const;

  // density / velocity / scalar of level L's interior cells into the buffer
  // out_[(what, L)] = d(block, interior cell, component), shown as
  // (block, x, y[, z]) or (dim, block, x, y[, z]) through strides.
  DeviceArray device_values(int level, int what, const char* name);

  // The leaf cell containing the centre of each cell of the uniform grid of
  // `level`: one list per level, see WhereView.
  std::vector<WhereView> locate(const std::vector<std::array<int, 3>>& cells, int level,
                                const char* what) const;

  static std::vector<double> to_host(const ProbeView& out);

  // ---- layout ----------------------------------------------------------------
  // Evaluate the geometry at the centres of cubes of `extent` cells (at
  // `level`) whose lower corners are `corners` (cell coordinates at `level`).
  std::vector<CellId> eval_geometry(int level, const std::vector<std::array<int, 3>>& corners,
                                    int extent) const;

  // ---- resting bodies with an interpolated wall (refined_links.hpp) ----------
  // As Solver: a body at rest with WallMethod::Auto or Interpolated is a wall
  // with interpolated bounce-back; everything else goes to the IBM.
  static bool is_wall_body(const GeometryOptions& o);

  template <class Body>
  CellId add_wall_body(const Body& body, const GeometryOptions& o);

  static Directions directions();

  // Body w at `level`, rasterised when first needed.
  const WallRaster& wall_raster(int w, int level) const;

  // Mark the cells inside the bodies with their ids, over what the geometry
  // gives, in the order of add_geometry(), as Solver (arguments as
  // eval_geometry). A body is rasterised
  // at a level only if a cube reaches into its window there.
  void mark_wall_bodies(int level, const std::vector<std::array<int, 3>>& corners, int extent,
                        std::vector<CellId>& ids) const;

  // std::invalid_argument for an opening without fluid in front of it.
  void check_openings(const std::vector<LevelTables>& t) const;

  // The link fractions of every level from the block tables, on the device.
  void make_wall_links(const std::vector<LevelTables>& t);

  auto geometry_eval() const {
    return [this](int level, const std::vector<std::array<int, 3>>& corners, int extent) {
      return eval_geometry(level, corners, extent);
    };
  }

  static void require_free(std::size_t need);

  // Blocks per level, the memory check, then the tables (refined_layout.hpp)
  // copied to the device.
  // leave_out: without the blocks of solid cells around a vessel.
  void create_levels(const std::set<Key>& leaves, bool leave_out);

  // Take these blocks out of the lists of a level (LeftOut).
  void leave_out_solid(int level, LevelTables& t) const;

  // Inlet profile velocities (set_boundary_profile) of every level, at the
  // cells whose id has a profile, halo cells included: the function at the
  // cell centres in level-0 units (periodic images wrapped into the domain).
  void fill_profiles();
  // The same for the blocks b at `coords` with wanted(b): put(padded cell, b, u) for each such cell,
  // ids(padded cell, b).
  template <class Wanted, class Ids, class Put>
  void eval_profiles(int L, const std::vector<std::array<int, 3>>& coords, const Wanted& wanted,
                     const Ids& ids, const Put& put) const;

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
  void sort_records(Level& l);

  // ---- finite-volume scalars (refined_weno.hpp) -------------------------------------
  // Their values live in fv_; Level::Scalar::c is a copy for the outputs, and
  // the populations h stay empty. The flow feels them through the force per cell:
  // force = given force (set_body_force_field) + buoyancy at the middle of the window (fv_force()),
  // so its kernels and the level interfaces need nothing else.
  bool any_fv() const { return !fv_.levels.empty(); }
  void no_populations(int s, const char* what) const;
  // The explicit update of the finest level needs 2^L D 4 dim <= 1.
  void fv_check_diffusivity(double d, const char* what) const;

  void alloc_fv(int s);

  // Whether there are porous zones.
  template <class Ids>
  void fv_geometry(const std::vector<Ids>& ids);

  // What run() cannot do with finite-volume scalars (empty: all is supported).
  std::string fv_unsupported() const;

  // One letter per scalar, in the order of ScalarScheme: in checkpoints, so do not change them.
  std::string fv_schemes() const {
    std::string t;
    for (const ScalarInfo& s : scalars_) {
      t += "lwmnuvc"[int(s.scheme)];
      if (s.finer > 1) t += std::to_string(s.finer);
    }
    return t;
  }

  // New values of scalar s, given in Level::Scalar::c (interior cells).
  void set_fv_values(int s);
  void fv_tables();  // fv_ for the blocks and ids of levels_, with empty arrays for its scalars
  void fv_add(int s);  // the arrays of scalar s

  // ---- finite-volume scalars on finer cells (refined_fine_scalar.hpp) ----------------
  using WeightView = Kokkos::View<Real***, Kokkos::LayoutRight, DeviceT>;
  struct Finer {
    int r = 1;                  // the same for all of them; 1: none
    Weno fv;                    // their values, on the blocks cut into r^dim
    WeightView along, inverse;  // split_mass()
    TableView table;            // table_ with the given fluxes and the transfer coefficients of walls times r
    double cfl = 0;             // largest CFL number of a finer cell in the window
  } finer_;
  std::size_t finer_bytes(int scalars) const {  // per block of the flow
    return scalars > 0 ? CutBlock<D, B>{finer_.r}.parts() * Weno::bytes_per_block(scalars, 0, false) : 0;
  }
  void finer_tables();                // finer_.fv for the blocks and ids of levels_, without scalars
  void finer_walls();                 // finer_.table
  void finer_refresh(int s);          // after new values: their halo cells
  // The values of a function: the finer cells, per level (part, cell), and the means in the cells of the flow with
  // their halo; finer_set() takes the first.
  std::vector<std::vector<double>> finer_values(const ScalarFn& fn, std::vector<std::vector<double>>& means) const;
  void finer_set(int s, const std::vector<std::vector<double>>& values);
  std::string finer_unsupported() const;  // what run() cannot do with them, or nothing

 public:  // with kernels
  void finer_fill(int s);             // from Level::Scalar::c, the same value in the finer cells of a cell
  template <int R>
  double finer_split(int L);
  void finer_window(int L);           // when the window of level L is complete: masses and densities
  void finer_copy(const CView& from, CView& to) const;  // a value per cell of the flow, or none
  void finer_step(int L, int s, typename Weno::Source src);
  void finer_finish(int L);           // after fv_.finish()
  // The values after a change of the blocks, from those before (was, on the blocks of `before`).
  void finer_transfer(int s, const Weno& was, const std::vector<Level>& before);

 private:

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
  FvBuoyancy fv_buoyancy() const;
  // The force per cell from the present values. New coefficients or a new given
  // force go to new arrays: force_state keeps the force of the last step (see
  // start_changed_force()). `values`: the scalars were set, which changes both.
  void update_fv_force(bool values);

  // The windows of all levels, at the start of one of level 0 with `left` steps to go in
  // run(): a power of two of flow steps, on a finer level at most twice as many as on the next
  // coarser one, within the limits
  //   m sum_a |rho u_a| <= 1/2 in every cell, 4 dim m D_L <= 1, m sigma <= 1/4,
  // and m fv_loss() <= 1 for the schemes other than Weno5 and with bounds. With limited face values or
  // bounds, no window ends within one of the next coarser level (refined_weno.hpp): the finest level would
  // hold the others at 2, 1, 1, .. steps. If all scalars have limited face values, level L can take 4 2^L steps.
  // With an eddy diffusivity, D_L is the diffusivity plus twice the largest eddy diffusivity of the
  // windows before (it can grow); the first windows of run(), where it is not known, have one step.
  void fv_windows(int left);

  // The finite-volume scalars after a flow step of level L: l.old holds the populations
  // that it streamed, l.cur what they became. True if it closed the window of the level.
  bool fv_step(int L);

  void start_fv();

 public:  // CUDA lambdas need a public enclosing function
  // Defined in refined_advance.hpp, compiled once per block size (group fv).
  // Copies the interior cells of scalar s: Level::Scalar::c to fv_ or back.
  void fv_copy(int L, int s, bool to_fv);
  // What a formula of the force reads of the finite-volume scalars: their value `steps` steps of the
  // level ahead, into Level::Scalar::c in the cells of the blocks and their halo. At (m + 1) / 2 steps
  // of the window, one less if the force goes one step on (KokkosSolver::fv_midpoint).
  void fv_ahead(int L, double steps);
  // The mean rates of the reactions in the window of level L that starts (window_rates()), each with the source
  // per cell of its scalar: what fv_step() adds.
  void fv_react(int L);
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
  void find_near(Level& l);
  void find_tracer_blocks();
  // What the surfaces of the porous zones add to the populations that are pulled from g, for the step and the
  // records (cell_values.hpp). output: with the force of the stored populations, as in sources().
  void porous_jump(int L, const FView& g, const ScalarsT& sc, bool output = false);
  // Two fluids: phi in the walls of the finest level, from their contact angles.
  template <class Cells>
  void wall_phase(int L, const PhaseParams<Real>& pp, const Cells& in) const;

 private:

  // ---- time stepping -----------------------------------------------------
  bool first_order() const { return cfg_.forcing == ForceTerm::FirstOrder; }

  // ---- ice (refined_ice.hpp) ----------------------------------------------
  struct {
    bool on = false, moved = false;  // moved: cells have changed since count_ice()
    Ice law;
    CellId id = 0;           // of the ice cells, a wall at rest for the flow
    std::vector<CView> phi;  // the share of water per level and cell
    FlagView next;           // the ids of the finest level after the step
    std::vector<CView> salt;  // held by the ice cells per level, with a salinity
    CView give;               // finest level: what an ice cell gives per side (ice_exchange())
    ScalarFn share;          // of ice at the start, for the first blocks of adaptive refinement
  } ice_;
  std::vector<FlatIce<DeviceT>> flat_ice_;  // as given to add_ice(); Level::flat_ice has their links
  bool is_ice(int s) const { return ice_.on && s == ice_.law.temperature; }
  bool salty() const { return ice_.on && ice_.law.salt >= 0; }
  bool is_ice_salt(int s) const { return salty() && s == ice_.law.salt; }
  void check_ice(const char* what) const;  // throws if a feature in use does not know ice
  template <class T = Real>
  IceLaw<T> ice_law() const;
  auto ice_pull(int L) const;

 public:  // (CUDA device lambdas may not live in private member functions)
  void fill_heat(int L, bool salt);         // the populations from the value c and the share of water; salt: the salinity too
  void ice_records(int L, const MView& out);  // the temperature and its flux in the records of the coupling
  void ice_step(int L);                     // the heat of a level, after its flow
  void ice_change();                        // the new ids on the finest level
  void count_ice();                         // Level::fluid
  void ice_values(int L, int s, const ValuesView& d) const;  // s: the temperature, the salinity, or -1: the share of water
  // Salt water, on the finest level: refined_ice_salt.hpp
  void ice_room();                // room for the salt in the finite volumes, before their step
  void ice_corners(bool after);   // water between ice cells that touch at a corner, before and after it
  void ice_exchange();            // salt between the ice and the water beside it, after it
  void ice_salt_ids();            // the ids of the finite volumes, after ice_change()
  // Blocks that follow the surface: refined_ice_follow.hpp
  using IceRows = Kokkos::View<Real* [4], Kokkos::LayoutRight, DeviceT>;
  void find_ice(int L, int first);
  std::vector<IceRows> ice_transfer(const std::vector<PhaseMoves>& moves, std::vector<Level>& next);
  void ice_fill(int L, const PhaseMoves& moves, const IceRows& rows, const FView& h_was, const CView& c_was,
                const FView& h, const CView& c);

 private:

  // ---- tracers (refined_particles.hpp) ------------------------------------
  using TreeView = Kokkos::View<int* [2], Kokkos::LayoutRight, DeviceT>;
  using TracerWalls = Kokkos::View<float**, Kokkos::LayoutRight, DeviceT>;
  using TracerSampler = BlockSampler<D, B, ValuesView, TracerWalls, TreeView>;
  double tracer_viscosity() const { return (cfg_.tau - 0.5) / 3.0; }  // of the flow, level-0 units
  void check_tracers(bool grains) const;  // throws if a feature in use does not know them
  void fill_tracer_field();    // the velocity of all cells as it is
  void start_tracers();        // before the first step of a run, and after a change of the blocks
  void step_tracers();         // after a level-0 step of the flow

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
    if (steps > 0 && tracers_.any()) start_tracers();
    if (ice_.on) check_ice("run");
    if (steps > 0) check_flat_ice("run");
    if (two_.on) {
      if (!tracers_.any()) return advance_two_fluids(steps);
      for (int s = 0; s < steps; ++s) {
        advance_two_fluids(1);
        step_tracers();
      }
      return;
    }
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
    find_area_flux();
    if (steps > 0) find_flat_ice();
    bool kept = false;  // the last window: scalar_flux()
    for (int s = 0; s < steps; ++s) {
      if (ibm_.active()) ibm_.begin_step(gravity_);
      if (any_fv() && fv_.levels[0].done == 0) {
        fv_windows(steps - s);
        const int m = fv_.levels[0].m;
        if (m == steps - s) start_fluxes(m), kept = true;
        fluxes_.start(true, m, time_step_ + m);
        fluxes_.on[1] = fluxes_.on[1] && m == steps - s;  // the last window
        fluxes_.add(true, -1, [&](const FluxRecord::Entry& e) {
          double sum = 0;
          for (int L = 0; L < num_levels(); ++L) sum += std::ldexp(m * area_flux_sum(L, e.id, e.s), -(D - 1) * L);
          return sum;
        });
      }
      if (!any_fv() && s == steps - 1) start_fluxes(1), kept = true;
      fluxes_.on[0] = false;  // but for the last window and the step before it, which an odd number of steps needs
      if (kept || (any_fv() ? fv_.levels[0].done == fv_.levels[0].m - 1 : s == steps - 2)) fluxes_.step(time_step_ + 1);
      if constexpr (kIsEddy<Model> || kIsViscosity<Model>)  // one kernel for all cases
        step_level<true, true>(0, Real(0), double(time_step_), model);
      else if (lattice)
        step_level<true, true>(0, Real(0), double(time_step_), model);
      else if (general)
        step_level<true, false>(0, Real(0), double(time_step_), model);
      else
        step_level<false, false>(0, Real(0), double(time_step_), model);
      fluxes_.ran = ++time_step_;
      if (tracers_.any()) step_tracers();
    }
    fluxes_.on[0] = fluxes_.on[1] = false;
    if (ice_.moved) count_ice();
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
    if (formula && !force_stays(L)) {  // the halo cells hold the force of the time t, the collision takes that of the end
      if (any_fv() && fv_.levels[L].done == 0)
        fv_ahead(L, 0.5 * (fv_.levels[L].m + 1) - (force_reads_flow() ? 1.0 : 0.0));
      update_force(L, t + std::ldexp(1.0, -L));
      window_force(L);
    }
    fill_sources(L, t + std::ldexp(1.0, -L), false);
    if constexpr (kIsViscosity<Model>)
      if (!nu_fixed_) update_viscosity(L, l.rate);
    if (any_fv() && fv_.levels[L].done == 0) {
      fv_.start_eddy(L);
      fv_react(L);
    }
    if (!any_fv() || fv_.levels[L].done == 0)
      for (auto& w : l.flat_ice) flat_ice_start<Exec>(w, flat_ice_cell(L, w));
    if (ibm_.on(L)) ibm_forcing(L);
    porous_jump(L, l.cur, scalars_for(L, true));
    if constexpr (Scalars)
      for (int s = 0; l.area_flux.cells.extent(0) > 0 && s < int(scalars_.size()); ++s)
        if (!scalars_[s].fv) add_area_flux(L, s, l.sc[s].h, CView());
    if constexpr (Scalars)
      for (auto& w : l.flat_ice) flat_ice_heat<Exec>(w, flat_ice_cell(L, w));
    stream_collide<General, Scalars>(L, here);
    std::swap(l.cur, l.old);
    for (auto& s : l.sc) std::swap(s.h, s.h_old);
    fluxes_.add(false, -1, [&](const FluxRecord::Entry& e) {
      return std::ldexp(last_flux(L, e.id, e.s), -D * L);
    });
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
    if (ice_.on) ice_step(L);  // and its records
    if (L + 1 < num_levels()) {
      step_level<General, Scalars>(L + 1, Real(0), t, model);
      step_level<General, Scalars>(L + 1, Real(0.5), t + std::ldexp(0.5, -L), model);
    }
    if (closed) {
      fv_.finish(L, table_);
      finer_finish(L);
    }
  }
  // The buoyancy of the finite-volume scalars at the middle of their window, added to the given force: at
  // the start of a window, with a formula in every step.
  void window_force(int L);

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
      if (planes_on()) {  // a stress on a free-slip face or a porous zone: the kernels with it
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
  void ibm_forcing(int L);

  // Cells of a level whose centre is inside an immersed body: the volume of
  // the fluid that moves with it, counted as Solver does (no links: q = 1).
  template <class Body>
  typename RefinedIbm<S, Exec, Real, B>::InsideFn inside_cells(const Body& body,
                                                               const Placement& place) const;

  CellId add_ibm(typename RefinedIbm<S, Exec, Real, B>::MarkerFn markers,
                 typename RefinedIbm<S, Exec, Real, B>::InsideFn inside, const ShapeMass& shape,
                 const GeometryOptions& o);

  // ---- output ----------------------------------------------------------------
  // Calls fn(block, interior cell, output index, weight) for every pair of a
  // level-L cell and a cell of the uniform level-M grid it overlaps; weight is
  // the fraction of the output cell it covers.
  template <class Fn>
  void for_each_sample(int L, int M, Fn&& fn) const;

 public:  // (CUDA device lambdas may not live in private member functions)
  using HostValues = Kokkos::View<double***, Kokkos::LayoutRight, Kokkos::HostSpace>;

  // A field resampled on the uniform level-M grid: what = 0 density,
  // 1 velocity (dim components), 2 + s scalar s; with two fluids 2 phi, 3 pressure.
  std::vector<double> sample(int M, int what) const;

  LevelBox level_box(int L) const override;

  std::vector<double> level_values(int L, int field) const override;

  // Values of the interior cells of every block of level L on the host:
  // (block, cell, component); what = -1 cell id, 0 density, 1 velocity,
  // 2 + s scalar s.
  HostValues block_values(int L, int what) const;

  // The velocity of inlet cell (p, b) with a profile (set_boundary_profile).
  KOKKOS_INLINE_FUNCTION static void profile_velocity(const TableView& t, const FlagView& f,
                                                      const FView& bc_u, int p, int b, double* v) {
    const CellId id = f(p, b);
    if (bc_u.data() == nullptr || !is_boundary(id) || !t(id).profile) return;
    for (int a = 0; a < D; ++a) v[a] = double(t(id).amp) * double(bc_u(p, a, b));
  }

  // The same on the device, into d(block, interior cell, component).
  void values_on_device(int L, int what, const ValuesView& d) const;

  // ---- post-processing: fields on the uniform level-M grid for LevelPost --------
  // `what` of values_on_device() for a field name, or -1.
  int field_index(const std::string& name) const;

  // Cell ids: of every block (block, cell, 0), and on the uniform grids of
  // levels 0 .. M. A cell of such a grid that covers finer cells is a boundary
  // cell only if they all are; one inside a coarser cell has that cell's id.
  struct GridIds {
    std::vector<HostValues> block;
    std::vector<std::vector<CellId>> grid;
  };
  GridIds grid_ids(int M) const;
  // Calls fn(index, index of the cell of the next coarser grid that holds it,
  // x[3]) for every cell of an n[0] x n[1] x n[2] grid.
  template <class Fn>
  static void for_each_coarse(const std::array<int, 3>& n, Fn&& fn);

  // Values v[L](block, cell, component) of every level on the uniform level-M
  // grid, from level 0 up: a cell that covers cells of this or a finer level
  // takes the mean of the fluid cells among them; one inside a coarser cell
  // takes that cell's value plus slope times offset (+- 1/4 coarse cell), with
  // the slope d1() of the coarser grid, one-sided next to a boundary.
  std::vector<double> resample(int M, const GridIds& ids, const std::vector<HostValues>& v,
                               int nc) const;

  LevelPost<Exec> level_post(int M, const char* what) const;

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

  int averaged_field(const std::string& name, const char* what) const;
  void need_products(const char* what) const {
    if (!avg_.products)
      throw std::logic_error(std::string("lattiflow::") + what +
                             ": start_averaging(..., products=true) first");
  }

  void accumulate_average();

  // advance() with a sample after every `every` steps, as in solver_impl.hpp.
  void advance_sampled(int steps);

  // Mean or rms fluctuation of an averaged field, per cell, then resampled.
  HostField average(int M, const GridIds& ids, const std::string& name, bool rms) const;

  HostField covariance(int M, const GridIds& ids, const std::string& a, const std::string& b) const;

  int probe_values() const { return 1 + D + int(scalars_.size()); }

  // Values of the probes level by level into out(sample, row, value), with
  // block_cell_values() like density() / velocity() / scalar().
  void record_probes(const std::vector<WhereView>& where, const ProbeView& out,
                     int sample) const;

  // Calls fn(block, interior cell, index in the box) for every cell of level L.
  template <class Fn>
  void for_each_box_cell(int L, const LevelBox& box, Fn&& fn) const;

  // The force was changed after a step, by D in level-0 units. The stored
  // populations hold half a step of the old force, and half a step is shorter on a
  // finer level (2^-L): the new force would start earlier there, at another time
  // than on level 0. So that every level changes the force half a level-0 step
  // after the last step, as one level does, the state becomes that of the velocity
  // u - D/(2 rho) with the new force:
  //   stored populations : j* += -(D/2)(1 - 2^-L)   (level 0: unchanged)
  //   interface records  : j  += -(D/2)(1 + 2^-L),  J += -C D/(2 rho)
  // with the second moments of the new momentum.
  void start_changed_force();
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
  void store_scalar_values(int L);

  // again: the flow has just been filled with the whole force, the buoyancy included.
  void fill_scalar(int L, int s, const CView& vals, double uniform, bool again = false);

  // The value C of scalar s in every padded cell of level L from its stored
  // populations: sum_i h*_i, with a source term C + Q/2 = sum_i h*_i solved for C
  // (fields.hpp scalar_from_populations).
  void scalar_from_populations(int L, int s);

  // The rate of the reaction of scalar s, per step of level L, at the stored values.
  CView reaction_rate(int L, int s) const;
  // The speed of the reactions (reaction_speed_at()) on each level, per step of the level; empty without one.
  std::vector<double> reaction_speeds() const;
  double reaction_speed() const override {
    double most = 0.0;
    const std::vector<double> v = reaction_speeds();
    for (int L = 0; L < int(v.size()); ++L) most = std::max(most, std::ldexp(v[L], L));
    return most;
  }
  // Runs change(), which alters values or reactions of the scalars, and keeps the stored populations at
  // sum_i h*_i = C + Q/2 with the reaction part of Q, and those before the collision at C - Q/2. change()
  // has filled the populations of scalar `fresh` anew, without a reaction (kNoScalar: of none, kAllScalars).
  static constexpr int kNoScalar = -1, kAllScalars = -2;
  template <class Change>
  void with_reactions(int fresh, const Change& change);
  // h* += (after - before) / 2 in equilibrium, for rates per cell (empty: none); both: h_old, before the
  // collision, loses it.
  void shift_reaction(int L, int s, const CView& before, const CView& after, bool both);

  // The stored populations of a scalar with a source term hold sum_i h*_i =
  // C + Q/2. When its source changes from `before` to `after` they are shifted
  // by (Q_after - Q_before) / 2, so that the value C (kept in c) does not jump
  // (fields.hpp shift_scalar_source). Every padded cell, like fill_scalar().
  void shift_source(int L, int s, const SrcT& before, const SrcT& after);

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
  // Values of porous zones that update_porous() has set since the last step. The outputs go on with
  // those of the last step; mark_state() puts the new ones into the table.
  std::map<CellId, BcEntry<Real>> porous_next_;
  void use_new_porous() {
    if (porous_next_.empty()) return;
    for (const auto& [id, e] : porous_next_) table_host_(id) = e;
    porous_next_.clear();
    Kokkos::deep_copy(table_, table_host_);
  }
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
  Tracers<D, Exec> tracers_;
  TracerSampler tracer_sampler_{};    // find_tracer_blocks()
  bool tracer_blocks_known_ = false;  // false after a change of the blocks or the boundaries
  bool brinkman_ = false;  // Level::sponge holds a Brinkman field (set_brinkman)
  RefinedIbm<S, Exec, Real, B> ibm_;  // immersed bodies (refined_ibm.hpp)
  std::vector<WallBody> wall_bodies_;  // resting bodies with an interpolated wall (refined_links.hpp)
  std::vector<std::pair<CellId, Opening>> openings_;  // of a vessel (mark_opening())
  mutable std::map<std::pair<int, int>, WallRaster> wall_rasters_;  // (body, level), during build()
  std::array<double, 3> gravity_{0.0, 0.0, 0.0};
  std::vector<ScalarInfo> scalars_;
  static constexpr int kFvMaxLevelWindow = 4;
  Weno fv_;                 // finite-volume scalars
  FluxRecord fluxes_;       // scalar_flux()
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

// The function bodies of the class, one file per topic
#include "lattiflow/detail/refined/refined_bodies.hpp"
#include "lattiflow/detail/refined/refined_fine_scalar.hpp"
#include "lattiflow/detail/refined/refined_forcing.hpp"
#include "lattiflow/detail/refined/refined_fv_scalars.hpp"
#include "lattiflow/detail/refined/refined_flat_ice.hpp"
#include "lattiflow/detail/refined/refined_ice.hpp"
#include "lattiflow/detail/refined/refined_ice_salt.hpp"
#include "lattiflow/detail/refined/refined_particles.hpp"
#include "lattiflow/detail/refined/refined_results.hpp"
#include "lattiflow/detail/refined/refined_scalars.hpp"
#include "lattiflow/detail/refined/refined_setup.hpp"
#include "lattiflow/detail/refined/refined_state.hpp"
#include "lattiflow/detail/refined/refined_wall_flux.hpp"
