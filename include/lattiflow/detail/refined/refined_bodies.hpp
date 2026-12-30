// RefinedKokkosSolver: solid and porous bodies, the immersed boundary method.
// The functions are declared, with comments, in refined_impl.hpp.
#pragma once

#include "lattiflow/detail/refined/refined_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::add_porous(const PorousZone& z) -> CellId {
  if (next_porous_ >= kMaxBoundaryIds)
    throw std::runtime_error("lattiflow: at most " + std::to_string(256 - kFirstPorousId) +
                             " porous zones can be registered");
  const CellId id = static_cast<CellId>(next_porous_++);
  table_host_(id) = make_porous_entry<Real>(z);
  Kokkos::deep_copy(table_, table_host_);
  return id;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::porous_jump(int L, const FView& g, const ScalarsT& sc, bool output) {
  if (next_porous_ == kFirstPorousId) return;
  Level& l = levels_[L];
  const FlagView flags = l.flags;
  const TableView table = table_;
  const NbrView nbr = l.nbr;
  if (!l.jump_known) {
    l.jump = list_cell_values<S::Q, Exec, Real, DeviceT>(
        index_t(Shape::cells) * l.nblocks, KOKKOS_LAMBDA(const index_t q) {
          const int b = q / Shape::cells, p = q - index_t(b) * Shape::cells;
          int x, y, z;
          Shape::place(p, x, y, z);
          if (x < 0 || x >= B || y < 0 || y >= B || z < 0 || z >= B) return false;  // the halo
          return at_porous_surface<S>(
              [&](int i) { return flags(p + Shape::up(S::cx(i), S::cy(i), S::cz(i)), b); }, flags(p, b));
        });
    l.porous_sides = decltype(l.porous_sides)("lattiflow::porous_sides", l.jump.cells.extent(0));
    l.jump_known = true;
  }
  const auto cells = l.jump.cells;
  const auto row = l.jump.row;
  const auto add = l.jump.value;
  const auto sides = l.porous_sides;
  const auto src = plane_sources(L, output);
  const Real nu3 = Real(1) / l.omega - Real(0.5), lev = Real(std::ldexp(1.0, -L));
  // As in the regular solver. A zone does not touch a refinement interface: both ends of a link are in the list.
  Kokkos::parallel_for(
      "lattiflow::porous_sides", Kokkos::RangePolicy<Exec>(0, cells.extent(0)), KOKKOS_LAMBDA(const int k) {
        const int b = cells(k) / Shape::cells, p = cells(k) - index_t(b) * Shape::cells;
        int x, y, z;
        Shape::place(p, x, y, z);
        Real G[3];
        block_given_force<S, SS, B, Real>(sc, src, nbr, x, y, z, b, 0, G);
        sides(k) = porous_side<S, Real>(table, flags(p, b), nu3, lev, G, [&](int j) { return Real(g(p, j, b)); });
      });
  Kokkos::parallel_for(
      "lattiflow::porous_jump", Kokkos::RangePolicy<Exec>(0, cells.extent(0)), KOKKOS_LAMBDA(const int k) {
        const int b = cells(k) / Shape::cells, p = cells(k) - index_t(b) * Shape::cells;
        int x, y, z;
        Shape::place(p, x, y, z);
        Real f[S::Q] = {};
        const auto place = [&](int q, int block) { return row(q + index_t(block) * Shape::cells); };
        porous_surface<S, Real>(
            [&](int i) { return flags(p + Shape::up(S::cx(i), S::cy(i), S::cz(i)), b); }, flags(p, b),
            [&](int i) {
              return sides(read_beside<S, B, Real>(place, nbr, x - S::cx(i), y - S::cy(i), z - S::cz(i), b));
            },
            [&](int i) { return Real(read_up<S, B, Real>(g, nbr, x, y, z, b, i)) + Real(g(p, S::opp(i), b)); }, nu3,
            f);
        for (int i = 1; i < S::Q; ++i) add(k, i) = f[i];
      });
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::update_porous(CellId id, const PorousZone& z) {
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
  porous_next_[id] = make_porous_entry<Real>(z);  // from the next step on
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::move_porous(CellId id, const PorousCoverage& cover,
    const GeometryOptions& o) {
  if (id < kFirstPorousId || id >= next_porous_ || ibm_.has(id))
    throw std::invalid_argument("lattiflow::RefinedSolver::move_porous: id " +
                                std::to_string(int(id)) + " is not a porous zone at rest");
  use_new_porous();
  const BcEntry<Real> e = table_host_(id);
  BcEntry<double> zone;
  zone.porosity = e.porosity;
  zone.inv_k = e.inv_k;
  zone.fe = e.fe;
  ibm_.add_porous(id, zone, PorousCoverageGrid{cover.n, cover.spacing, cover.origin, cover.centre, cover.values}, o);
  table_host_(id) = BcEntry<Real>{};
  Kokkos::deep_copy(table_, table_host_);
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::add_geometry(const Mesh& mesh,
    const GeometryOptions& o) -> CellId {
  if (D != 3)
    throw std::invalid_argument("lattiflow::RefinedSolver::add_geometry: a Mesh needs a 3D "
                                "lattice (use a Polygon in 2D)");
  if (mesh.triangles.empty()) throw std::invalid_argument("lattiflow: empty mesh");
  check_vessel(o);
  if (is_wall_body(o)) return add_wall_body(mesh, o);
  return add_ibm(
      [mesh, pl = o.placement](double f) {
        Placement p = pl;
        p.scale *= f;
        for (double& v : p.offset) v *= f;
        return make_markers(mesh, p, kIbmSpacing, kIbmRetraction);
      },
      inside_cells(mesh, o.placement), shape_mass(mesh, o.placement), o);
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::add_geometry(const Polygon& poly,
    const GeometryOptions& o) -> CellId {
  if (D != 2)
    throw std::invalid_argument("lattiflow::RefinedSolver::add_geometry: a Polygon needs a 2D "
                                "lattice (use a Mesh in 3D)");
  if (poly.points.size() < 3)
    throw std::invalid_argument("lattiflow: a polygon needs at least 3 points");
  check_vessel(o);
  if (is_wall_body(o)) return add_wall_body(poly, o);
  return add_ibm(
      [poly, pl = o.placement](double f) {
        Placement p = pl;
        p.scale *= f;
        for (double& v : p.offset) v *= f;
        return make_markers(poly, p, kIbmSpacing, kIbmRetraction);
      },
      inside_cells(poly, o.placement), shape_mass(poly, o.placement), o);
}

template <class S, class Exec, class Real, int B>
std::array<double, 6> RefinedKokkosSolver<S, Exec, Real, B>::boundary_force(CellId id,
    std::array<double, 3> centre) const {
  no_two_fluids("boundary_force");
  if (ibm_.has(id)) return ibm_.force(id, centre);
  if (id >= kFirstPorousId && id < next_porous_) return porous_force(id, centre);
  if (!is_boundary(id) || id >= next_id_)
    throw std::invalid_argument("lattiflow::RefinedSolver::boundary_force: id " +
                                std::to_string(int(id)) +
                                " is neither a boundary registered with add_boundary() nor a "
                                "body or porous zone added with add_geometry() or add_porous()");
  require_flow(table_host_(id).type, id, "boundary_force");
  const std::array<double, 7> sum = link_sums(id, centre, "boundary_force");
  std::array<double, 6> out;
  std::copy_n(sum.begin(), 6, out.begin());
  return out;
}

template <class S, class Exec, class Real, int B>
double RefinedKokkosSolver<S, Exec, Real, B>::boundary_flow(CellId id) const {
  no_two_fluids("boundary_flow");
  if (!is_boundary(id) || id >= next_id_)
    throw std::invalid_argument("lattiflow::RefinedSolver::boundary_flow: id " + std::to_string(int(id)) +
                                " is not a registered boundary");
  require_flow(table_host_(id).type, id, "boundary_flow");
  return link_sums(id, {0.0, 0.0, 0.0}, "boundary_flow")[6];
}

template <class S, class Exec, class Real, int B>
std::array<double, 7> RefinedKokkosSolver<S, Exec, Real, B>::link_sums(CellId id, std::array<double, 3> centre,
                                                                       const char* call) const {
  require_built(call);
  std::array<double, 7> out{};
  for (int L = 0; L < num_levels(); ++L) {
    const Level& l = levels_[L];
    if (l.nblocks == 0) continue;
    WhereView coords("lattiflow::block_coords", l.nblocks);
    Kokkos::deep_copy(coords,
                      Kokkos::View<const int* [3], Kokkos::LayoutRight, Kokkos::HostSpace,
                                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>(l.coords[0].data(),
                                                                            l.nblocks));
    BlockMomentumExchange<S, Real, FView, FlagView, TableView, WhereView, NbrView, B> fn{
        7, l.cur, l.flags, table_, coords, id, std::ldexp(1.0, -L),
        {centre[0], centre[1], centre[2]}, l.nbr, l.links, l.bc_u, openings_.empty() ? 0.0 : 1.0};
    std::array<double, 7> sum{};
    Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> res(
        sum.data(), 7);
    Kokkos::parallel_reduce("lattiflow::refined_momentum_exchange",
                            Policy(0, Shape::interior * l.nblocks), fn, res);
    Kokkos::fence();
    const double scale = std::ldexp(1.0, -(D - 1) * L);
    for (int k = 0; k < 7; ++k) out[k] += scale * sum[k];
  }
  return out;
}

template <class S, class Exec, class Real, int B>
std::array<double, 6> RefinedKokkosSolver<S, Exec, Real, B>::porous_force(CellId id,
    std::array<double, 3> centre) const {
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

template <class S, class Exec, class Real, int B>
bool RefinedKokkosSolver<S, Exec, Real, B>::is_wall_body(const GeometryOptions& o) {
  bool moving = o.moved_by_flow();
  for (int a = 0; a < 3; ++a)
    moving = moving || o.velocity[a] != 0.0 || o.angular_velocity[a] != 0.0;
  if (o.method == WallMethod::Interpolated && moving)
    throw std::invalid_argument("lattiflow::add_geometry: a moving body needs WallMethod::IBM "
                                "(or Auto)");
  return o.method == WallMethod::Interpolated || (o.method == WallMethod::Auto && !moving);
}

template <class S, class Exec, class Real, int B>
template <class Body>
auto RefinedKokkosSolver<S, Exec, Real, B>::add_wall_body(const Body& body,
    const GeometryOptions& o) -> CellId {
  if (!levels_.empty())
    throw std::invalid_argument(
        "lattiflow::RefinedSolver::add_geometry: a body at rest with an interpolated wall "
        "(WallMethod::Interpolated, or Auto without a motion) must be added before build(): "
        "the refinement is static and build() marks the cells of the body. After build() "
        "only immersed boundary bodies (WallMethod::IBM) can be added");
  const CellId id = add_boundary({BoundaryType::Wall});
  wall_bodies_.push_back(make_wall_body(id, body, o.placement, o.fluid_inside));
  return id;
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::directions() -> Directions {
  Directions d;
  d.q = S::Q;
  for (int i = 0; i < S::Q; ++i) d.c.push_back({S::cx(i), S::cy(i), S::cz(i)});
  return d;
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::wall_raster(int w, int level) const -> const WallRaster& {
  auto it = wall_rasters_.find({w, level});
  if (it == wall_rasters_.end())
    it = wall_rasters_
             .emplace(std::pair<int, int>{w, level},
                      rasterize_body(wall_bodies_[w], level, grid(level), D, directions()))
             .first;
  return it->second;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::mark_wall_bodies(int level,
    const std::vector<std::array<int, 3>>& corners, int extent,
    std::vector<CellId>& ids) const {
  const int ez = D == 3 ? extent : 1;
  const std::array<int, 3> g = grid(level);
  const auto wrapped = [](int i, int n) { return (i % n + n) % n; };
  for (int w = 0; w < int(wall_bodies_.size()); ++w) {
    std::array<int, 3> lo, n;
    body_window(wall_bodies_[w], level, g, D, lo, n);
    const bool all = wall_bodies_[w].fluid_inside;  // solid everywhere but inside the shape
    if (!all && (n[0] <= 0 || n[1] <= 0 || n[2] <= 0)) continue;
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
      if (!all && !(reaches(c[0], 0) && reaches(c[1], 1) && reaches(c[2], 2))) {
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
  const double h = std::ldexp(1.0, -level);
  CellId vessel = kFluid;
  for (const WallBody& w : wall_bodies_)
    if (w.fluid_inside) vessel = w.id;
  for (const auto& [id, o] : openings_) {
    std::size_t k = 0;
    for (const auto& c : corners)
      for (int cz = 0; cz < ez; ++cz)
        for (int cy = 0; cy < extent; ++cy)
          for (int cx = 0; cx < extent; ++cx, ++k) {
            const OpeningCell kind =
                opening_cell(o, {(wrapped(c[0] + cx, g[0]) + 0.5) * h, (wrapped(c[1] + cy, g[1]) + 0.5) * h,
                                 D == 3 ? (wrapped(c[2] + cz, g[2]) + 0.5) * h : 0.0});
            if (kind == OpeningCell::Opening) ids[k] = id;
            if (kind == OpeningCell::Wall && !is_boundary(ids[k])) ids[k] = vessel;
          }
  }
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::mark_opening(CellId id, const Opening& opening) {
  if (!levels_.empty())
    throw std::logic_error("lattiflow::RefinedSolver::mark_opening: call it before build(), which marks the cells");
  if (!is_boundary(id) || id >= next_id_)
    throw std::invalid_argument("lattiflow::RefinedSolver::mark_opening: id " + std::to_string(int(id)) +
                                " was not returned by add_boundary()");
  openings_.push_back({id, checked_opening(opening, D)});
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::check_openings(const std::vector<LevelTables>& t) const {
  for (const auto& [id, o] : openings_) {
    bool fluid = false;
    for (int L = 0; L < int(t.size()) && !fluid; ++L) {
      const double h = std::ldexp(1.0, -L);
      for (int b = 0; b < t[L].nblocks && !fluid; ++b)
        for (int r = 0; r < Shape::interior && !fluid; ++r) {
          int x, y, z;
          Shape::coords(r, x, y, z);
          const CellId* flags = &t[L].flags[std::size_t(b) * Shape::cells];
          if (flags[Shape::index(x, y, z)] != id) continue;
          for (int i = 1; i < S::Q && !fluid; ++i) {
            const int n[3] = {x + S::cx(i), y + S::cy(i), z + S::cz(i)};
            const auto at = [&](int a) { return (t[L].coords[b][a] * B + n[a] + 0.5) * h; };
            fluid = !is_boundary(flags[Shape::index(n[0], n[1], n[2])]) &&
                    before_opening(o, {at(0), at(1), D == 3 ? at(2) : 0.0}) > kOpeningEdge;
          }
        }
    }
    if (!fluid) opening_without_fluid();
  }
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::make_wall_links(const std::vector<LevelTables>& t) {
  if (wall_bodies_.empty()) return;
  std::vector<long long> cells(wall_bodies_.size(), 0);
  long long all = 0;
  for (int L = 0; L < int(t.size()); ++L) {
    Level& l = levels_[L];
    all += (long long)(l.nblocks) * Shape::interior;
    std::vector<const WallRaster*> rasters(wall_bodies_.size(), nullptr);
    for (int w = 0; w < int(wall_bodies_.size()); ++w)
      if (auto it = wall_rasters_.find({w, L}); it != wall_rasters_.end()) rasters[w] = &it->second;
    const LinkTable lt = make_block_links<D, B, Real>(L, t[L], wall_bodies_, rasters, directions());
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
    if (wall_bodies_[w].fluid_inside && cells[w] == all)
      throw std::invalid_argument("lattiflow::add_geometry: the shape holds no cell centre (check its "
                                  "placement and size)");
  for (std::size_t w = 0; w < wall_bodies_.size(); ++w)
    if (cells[w] == 0)
      throw std::invalid_argument(
          "lattiflow::add_geometry: body " + std::to_string(int(wall_bodies_[w].id)) +
          " covers no cell centre (check its placement and size)");
  wall_rasters_.clear();  // the windows are not needed after build()
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::require_free(std::size_t need) {
  const std::size_t avail = free_device_bytes<Exec>();
  if (need > avail)
    throw std::runtime_error("lattiflow: the refined grid needs " +
                             std::to_string(need / 1073741824.0) + " GiB but only " +
                             std::to_string(avail / 1073741824.0) + " GiB is free on " +
                             Exec::name());
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::window_force(int L) {
  if (!fv_force_b_.any || (fv_.levels[L].done != 0 && !has_force_formula())) return;
  const auto& v = fv_.levels[L];
  fv_force(L, levels_[L].force, levels_[L].given, fv_force_b_,
           0.5 * v.m * std::ldexp(1.0, -L) / (v.t_now - v.t_old));
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::ibm_forcing(int L) {
  const Level& l = levels_[L];
  const Real scale = Real(std::ldexp(1.0, -L));
  const Real f[3] = {Real(force_[0]) * scale, Real(force_[1]) * scale, Real(force_[2]) * scale};
  ibm_.forcing(L, l.cur, l.flags, l.nbr, scalars_for(L, true), f, grid(L), sources(L),
               state_viscosity(L));
}

template <class S, class Exec, class Real, int B>
template <class Body>
auto RefinedKokkosSolver<S, Exec, Real, B>::inside_cells(const Body& body,
    const Placement& place) const -> typename RefinedIbm<S, Exec, Real, B>::InsideFn {
  return [this, w = make_wall_body(kFluid, body, place)](int L) {
    Directions rest;
    rest.q = 1;
    const WallRaster r = rasterize_body(w, L, grid(L), D, rest);
    std::vector<std::array<double, 3>> cells;
    std::size_t c = 0;
    for (int x = 0; x < r.n[0]; ++x)
      for (int y = 0; y < r.n[1]; ++y)
        for (int z = 0; z < r.n[2]; ++z)
          if (r.inside[c++]) cells.push_back({r.lo[0] + x + 0.5, r.lo[1] + y + 0.5, r.lo[2] + z + 0.5});
    return cells;
  };
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::add_ibm(typename RefinedIbm<S, Exec, Real,
    B>::MarkerFn markers,
    typename RefinedIbm<S, Exec, Real, B>::InsideFn inside, const ShapeMass& shape,
    const GeometryOptions& o) -> CellId {
  const CellId id = add_boundary({BoundaryType::Wall});  // an id only: no cell is marked
  try {
    ibm_.add(id, std::move(markers), std::move(inside), shape, o);
  } catch (...) {
    --next_id_;
    throw;
  }
  return id;
}

}  // namespace lattiflow::detail
