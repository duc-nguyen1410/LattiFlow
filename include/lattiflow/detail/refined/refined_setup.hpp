// RefinedKokkosSolver: the grid, its start values, boundaries and cell ids.
// The functions are declared, with comments, in refined_impl.hpp.
#pragma once

#include "lattiflow/detail/refined/refined_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::add_boundary(const Boundary& b) -> CellId {
  if (next_id_ >= kFirstPorousId)
    throw std::runtime_error("lattiflow: at most " + std::to_string(kFirstPorousId - 1) +
                             " boundary ids can be registered");
  const CellId id = static_cast<CellId>(next_id_++);
  update_boundary(id, b);
  return id;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::update_boundary(CellId id, const Boundary& b) {
  if (id == kFluid || id >= next_id_)
    throw std::invalid_argument("lattiflow::update_boundary: id " + std::to_string(int(id)) +
                                " was not returned by add_boundary()");
  bool interpolated = false;
  for (const auto& w : wall_bodies_) interpolated = interpolated || w.id == id;
  if (interpolated) require_at_rest(b);
  require_interpolated(b, interpolated);
  const bool profile = table_host_(id).profile;  // set_boundary_profile() stays
  table_host_(id) = make_bc_entry<Real>(b, D);
  table_host_(id).profile = profile && b.type == BoundaryType::Velocity;
  Kokkos::deep_copy(table_, table_host_);
  two_.new_table = true;
  tracer_blocks_known_ = false;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_boundary_profile(CellId id, const VectorFn& u) {
  if (!is_boundary(id) || id >= next_id_)
    throw std::invalid_argument("lattiflow::set_boundary_profile: id " + std::to_string(int(id)) +
                                " was not returned by add_boundary()");
  if (!u) throw std::invalid_argument("lattiflow::set_boundary_profile: empty function");
  profiles_[id] = u;
  table_host_(id).profile = true;
  Kokkos::deep_copy(table_, table_host_);
  fill_profiles();
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::build(const GeometryFn& geometry,
    const Refinement& refinement) {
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
    // Refinement::near of a vessel is for its wall, not for the solid cells far from the fluid.
    const std::ptrdiff_t per = std::ptrdiff_t(e) * e * ez;
    for (const WallBody& w : wall_bodies_)
      for (auto own = ids.begin(); w.fluid_inside && own != ids.end(); own += per)
        if (std::all_of(own, own + per, [&](CellId id) { return id == w.id; })) std::fill(own, own + per, kFluid);
    return ids;
  };
  const std::set<Key> leaves = make_leaves<D, B>(nb_, refinement, eval);
  try {
    create_levels(leaves, !refinement.adaptive && !two_.on);
    fill_profiles();
    std::vector<std::vector<std::array<int, 3>>> coords;
    std::vector<LeftOut> solid;
    for (const auto& l : levels_) coords.push_back(l.coords);
    for (const auto& l : levels_) solid.push_back(l.solid);
    using Change = typename RefinedIbm<S, Exec, Real, B>::Change;
    if (refinement.adaptive) ibm_.at_next_change(Change::Later);
    ibm_.built(coords, nb_, solid);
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

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_uniform(double rho, double ux, double uy, double uz) {
  require_built("set_uniform");
  no_two_fluids("set_uniform (use set_phase)");
  fill_flow({}, rho, ux, uy, D == 2 ? 0.0 : uz);
  restart_ = [this, rho, ux, uy, uz] { set_uniform(rho, ux, uy, uz); };
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_fields(const ScalarFn& rho, const VectorFn& u) {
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

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::fill_flow(const std::vector<StateView>& cells,
    double rho0, double ux0, double uy0,
    double uz0) {
  use_new_porous();
  for (int L = 0; L < num_levels(); ++L) fill_sources(L, 0.0);
  fill_levels(cells, rho0, ux0, uy0, uz0);
  if (!has_force_formula()) return;
  start_force(0.0);
  fill_levels(cells, rho0, ux0, uy0, uz0);
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::fill_levels(const std::vector<StateView>& cells,
    double rho0, double ux0, double uy0,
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
      for (int L = 0; L < num_levels() && !scalars_[s].fv; ++L)
        fill_scalar(L, s, levels_[L].sc[s].c, 0.0, true);
  });
  for (int s = 0; s < nsc; ++s)
    if (!scalars_[s].fv) init_scalar_moments(s);
  time_step_ = 0;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::init_moments() {
  for (int L = 0; L < num_levels(); ++L) {
    porous_jump(L, levels_[L].old, scalars_for(L, false));
    store_moments(L, levels_[L].old, scalars_for(L, false));
    if (ice_.on) ice_records(L, levels_[L].mom_new);
    Kokkos::deep_copy(levels_[L].mom_old, levels_[L].mom_new);
  }
  Kokkos::fence();
}

template <class S, class Exec, class Real, int B>
std::vector<int> RefinedKokkosSolver<S, Exec, Real, B>::fluid_records(int level) const {
  const Level& l = levels_[level];
  const auto cells = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), l.mom_cells);
  const auto f = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), l.flags);
  std::vector<int> rows;
  for (int k = 0; k < int(cells.extent(0)); ++k)
    if (!is_boundary(f(cells(k, 0), cells(k, 1)))) rows.push_back(k);
  return rows;
}

template <class S, class Exec, class Real, int B>
int RefinedKokkosSolver<S, Exec, Real, B>::built_level(int level, const char* what) const {
  require_built(what);
  if (level < 0 || level >= num_levels())
    throw std::out_of_range(std::string("lattiflow::") + what + ": level " +
                            std::to_string(level) + " out of range (have " +
                            std::to_string(num_levels()) + ")");
  return level;
}

template <class S, class Exec, class Real, int B>
std::vector<CellId> RefinedKokkosSolver<S, Exec, Real, B>::eval_geometry(int level,
    const std::vector<std::array<int, 3>>& corners,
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
  for (CellId id : ids) {
    if (id >= kFirstPorousId && ibm_.has(id)) moving_shape_marked(id);
    if ((is_boundary(id) && id >= next_id_) || (id >= kFirstPorousId && id >= next_porous_))
      throw std::invalid_argument("lattiflow: the geometry returned id " + std::to_string(int(id)) +
                                  ", which was not registered with add_boundary()");
  }
  mark_wall_bodies(level, corners, extent, ids);
  return ids;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::leave_out_solid(int level, LevelTables& t) const {
  constexpr std::size_t kAtOnce = 1024;  // blocks, for the memory of the geometry function
  for (const WallBody& w : wall_bodies_) {
    if (!w.fluid_inside) continue;
    std::vector<std::array<int, 3>> made;
    for (std::size_t first = 0; first < t.coords.size(); first += kAtOnce) {
      const std::size_t n = std::min(kAtOnce, t.coords.size() - first);
      std::vector<std::array<int, 3>> corners;
      for (std::size_t b = first; b < first + n; ++b)
        corners.push_back({t.coords[b][0] * B, t.coords[b][1] * B, t.coords[b][2] * B});
      const std::vector<CellId> ids = eval_geometry(level, corners, B);
      for (std::size_t b = 0; b < n; ++b) {
        const auto own = ids.begin() + std::ptrdiff_t(b * Shape::interior);
        const bool solid = std::all_of(own, own + Shape::interior, [&](CellId id) { return id == w.id; });
        if (solid && t.solid.block >= 0) {
          t.solid.places.push_back(t.coords[first + b]);
          continue;
        }
        if (solid) t.solid.block = int(made.size());
        made.push_back(t.coords[first + b]);
      }
    }
    t.coords = std::move(made);
    t.nblocks = int(t.coords.size());
    return;  // one vessel per grid: a second one makes the first solid
  }
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::create_levels(const std::set<Key>& leaves, bool leave_out) {
  std::vector<LevelTables> t = block_lists(leaves);
  require_countable(t, Shape::cells);
  const int nlev = int(t.size());
  levels_.assign(nlev, Level{});
  for (int L = 0; L < nlev; ++L) {
    if (leave_out) leave_out_solid(L, t[L]);
    levels_[L].nblocks = t[L].nblocks;
    levels_[L].coords = t[L].coords;
    levels_[L].solid = t[L].solid;
  }

  require_free(memory_bytes());
  BlockTree<D> tree(nb_, t);
  for (int L = 0; L < nlev; ++L)
    for (const auto& c : t[L].solid.places) tree.nodes[tree.make({L, c[0], c[1], c[2]})].block = t[L].solid.block;
  make_tables<D, B, Real>(tree, t, geometry_eval());
  check_openings(t);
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

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::fill_profiles() {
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

template <class S, class Exec, class Real, int B>
template <class Wanted, class Ids, class Put>
void RefinedKokkosSolver<S, Exec, Real, B>::eval_profiles(int L, const std::vector<std::array<int,
    3>>& coords, const Wanted& wanted,
    const Ids& ids, const Put& put) const {
  const int n[3] = {cfg_.nx << L, cfg_.ny << L, D == 3 ? cfg_.nz << L : 1};
  const double hL = std::ldexp(1.0, -L);
  for (const auto& [id, fn] : profiles_) {
    std::vector<double> x, y, z;
    std::vector<std::array<int, 2>> at;  // (padded cell, block)
    for (int b = 0; b < int(coords.size()); ++b)
      for (int p = 0; p < (wanted(b) ? Shape::cells : 0); ++p) {
        if (ids(p, b) != id) continue;
        int c[3];
        Shape::place(p, c[0], c[1], c[2]);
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

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::sort_records(Level& l) {
  constexpr int rows = Shape::interior / B;  // of a block
  const int n = int(l.mom_cells.extent(0));
  l.row_first = IndexList("lattiflow::row_first", index_t(rows) * l.nblocks + 1);
  l.row_records = CellList("lattiflow::row_records", n, 2);
  int x, y, z;
  const auto row = [&](int k) {
    Shape::place(l.mom_cells(k, 0), x, y, z);
    return index_t(l.mom_cells(k, 1)) * rows + y + z * B;
  };
  std::vector<index_t> next(l.row_first.extent(0) + 1, 0);
  for (int k = 0; k < n; ++k) ++next[row(k) + 2];
  for (std::size_t r = 1; r < next.size(); ++r) next[r] += next[r - 1];
  for (int k = 0; k < n; ++k) {
    const index_t to = next[row(k) + 1]++;
    l.row_records(to, 0) = x;
    l.row_records(to, 1) = k;
  }
  for (std::size_t r = 0; r < l.row_first.extent(0); ++r) l.row_first(r) = next[r];
}

}  // namespace lattiflow::detail
