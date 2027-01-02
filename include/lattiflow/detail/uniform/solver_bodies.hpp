// KokkosSolver: solid and porous bodies, the immersed boundary method.
// The functions are declared, with comments, in solver_impl.hpp.
#pragma once

#include "lattiflow/detail/uniform/solver_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::add_porous(const PorousZone& z) -> CellId {
  if (next_porous_ >= kMaxBoundaryIds)
    throw std::runtime_error("lattiflow: at most " + std::to_string(256 - kFirstPorousId) +
                             " porous zones can be registered");
  const CellId id = static_cast<CellId>(next_porous_++);
  table_host_(id) = make_porous_entry<Real>(z);
  Kokkos::deep_copy(table_, table_host_);
  return id;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::update_porous(CellId id, const PorousZone& z) {
  if (id < kFirstPorousId || id >= next_porous_)
    throw std::invalid_argument("lattiflow::update_porous: id " + std::to_string(int(id)) +
                                " was not returned by add_porous()");
  if (pm_.has(id)) {  // a moving shape: its drag is not in the table of the kernels
    PorousMotionT::set_zone(pm_.body(id), make_porous_entry<double>(z));
    return;
  }
  porous_next_[id] = make_porous_entry<Real>(z);  // from the next step on
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::move_porous(CellId id, const PorousCoverage& cover,
    const GeometryOptions& o) {
  if (id < kFirstPorousId || id >= next_porous_ || pm_.has(id))
    throw std::invalid_argument("lattiflow::move_porous: id " + std::to_string(int(id)) +
                                " is not a porous zone at rest");
  use_new_porous();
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

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::mark_porous(CellId id, const std::vector<CellId>& inside) {
  if (id < kFirstPorousId || id >= next_porous_)
    throw std::invalid_argument("lattiflow::mark_porous: id " + std::to_string(int(id)) +
                                " was not returned by add_porous()");
  if (pm_.has(id)) moving_shape_marked(id);
  if (inside.size() != std::size_t(cells_))
    throw std::invalid_argument("lattiflow::mark_porous: got " + std::to_string(inside.size()) +
                                " values, expected nx*ny*nz = " + std::to_string(cells_));
  if (ids_host_.empty()) ids_host_.assign(std::size_t(cells_), kFluid);
  for (std::size_t k = 0; k < inside.size(); ++k)
    if (inside[k] && !is_boundary(ids_host_[k])) ids_host_[k] = id;
  upload_ids();
  has_boundaries_ = true;  // a porous zone: the general kernel
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::porous_jump(const ForcingT& F) {
  const FView f = f_;
  const FlagView flags = flags_;
  const TableView table = table_;
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  if (!jump_known_) {
    jump_ = list_cell_values<S::Q, Exec, Real, DeviceT>(cells_, KOKKOS_LAMBDA(const index_t idx) {
      int x, y, z;
      cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
      const Upstream<S> up(x, y, z, nx, ny, nz);
      const auto id = [&](int i) {
        int xs, ys, zs;
        up(i, xs, ys, zs);
        return flags(xs, ys, zs);
      };
      return at_porous_surface<S>(id, flags(x, y, z));
    });
    porous_sides_ = decltype(porous_sides_)("lattiflow::porous_sides", jump_.cells.extent(0));
    jump_known_ = true;
  }
  const auto cells = jump_.cells;
  const auto row = jump_.row;
  const auto add = jump_.value;
  const auto sides = porous_sides_;
  const Real nu3 = Real(1) / omega_ - Real(0.5);
  Kokkos::Array<FView, kMaxScalars> h;
  for (int s = 0; s < F.n; ++s) h[s] = scalars_[s].h;
  // First what every link needs from the cells at its two ends, once per cell. Both are in the list.
  Kokkos::parallel_for(
      "lattiflow::porous_sides", Kokkos::RangePolicy<Exec>(0, cells.extent(0)), KOKKOS_LAMBDA(const int k) {
        int x, y, z;
        cell_coords<Layout>(cells(k), nx, ny, nz, x, y, z);
        Real G[3];
        // C comes from the input populations, as in the step: F.c can hold the value before a set_scalar()
        F.given(x, y, z, G, [&](int s) {
          Real c = 0;
          for (int j = 0; j < SS::Q; ++j) c += Real(h[s](x, y, z, j));
          return c;
        });
        sides(k) = porous_side<S, Real>(table, flags(x, y, z), nu3, Real(1), G,
                                        [&](int j) { return Real(f(x, y, z, j)); });
      });
  Kokkos::parallel_for(
      "lattiflow::porous_jump", Kokkos::RangePolicy<Exec>(0, cells.extent(0)), KOKKOS_LAMBDA(const int k) {
        int x, y, z;
        cell_coords<Layout>(cells(k), nx, ny, nz, x, y, z);
        const Upstream<S> up(x, y, z, nx, ny, nz);
        const auto id = [&](int i) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          return flags(xs, ys, zs);
        };
        const auto side = [&](int i) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          return sides(row(cell_index<Layout>(xs, ys, zs, nx, ny, nz)));
        };
        const auto pair = [&](int i) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          return Real(f(xs, ys, zs, i)) + Real(f(x, y, z, S::opp(i)));
        };
        Real g[S::Q] = {};
        porous_surface<S, Real>(id, flags(x, y, z), side, pair, nu3, g);
        for (int i = 1; i < S::Q; ++i) add(k, i) = g[i];
      });
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::add_geometry(const Mesh& mesh, const GeometryOptions& o) -> CellId {
  if (S::dim != 3)
    throw std::invalid_argument("lattiflow::add_geometry: a Mesh needs a 3D lattice (use a "
                                "Polygon in 2D)");
  check_vessel(o);
  const std::array<int, 3> grid = {cfg_.nx, cfg_.ny, cfg_.nz};
  if (uses_ibm(o)) return add_ibm_body(make_markers(mesh, o.placement, kIbmSpacing, kIbmRetraction),
                                       cells_inside(mesh, o.placement, grid), shape_mass(mesh, o.placement), o);
  return add_body(detail::rasterize(mesh, o.placement, grid, dirs(), {0, 0, 0}, o.fluid_inside), o);
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::add_geometry(const Polygon& polygon,
    const GeometryOptions& o) -> CellId {
  if (S::dim != 2)
    throw std::invalid_argument("lattiflow::add_geometry: a Polygon needs a 2D lattice (use a "
                                "Mesh in 3D)");
  check_vessel(o);
  const std::array<int, 3> grid = {cfg_.nx, cfg_.ny, cfg_.nz};
  if (uses_ibm(o)) return add_ibm_body(make_markers(polygon, o.placement, kIbmSpacing, kIbmRetraction),
                                       cells_inside(polygon, o.placement, grid), shape_mass(polygon, o.placement), o);
  return add_body(detail::rasterize(polygon, o.placement, grid, dirs(), {0, 0, 0}, o.fluid_inside), o);
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_body_motion(CellId id, std::array<double, 3> velocity,
    std::array<double, 3> angular_velocity) {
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
    own_velocity(b);
}

template <class S, class Exec, class Real>
std::vector<BodyRecord> KokkosSolver<S, Exec, Real>::body_history(CellId id, bool clear) {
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

template <class S, class Exec, class Real>
std::array<double, 6> KokkosSolver<S, Exec, Real>::boundary_force(CellId id, std::array<double,
    3> centre) const {
  for (std::size_t b = 0; b < ibm_.size(); ++b)
    if (ibm_[b].id == id) return ibm_force(int(b), centre);
  if (pm_.has(id)) return pm_.force(id, centre);
  if (id >= kFirstPorousId && id < next_porous_) return porous_force(id, centre);
  if (!is_boundary(id) || id >= next_id_)
    throw std::invalid_argument("lattiflow::boundary_force: id " + std::to_string(int(id)) +
                                " is not a registered boundary or porous zone");
  detail::require_flow(table_host_(id).type, id, "boundary_force");
  const std::array<double, 7> sum = link_sums(id, centre, "boundary_force");
  std::array<double, 6> out;
  std::copy_n(sum.begin(), 6, out.begin());
  return out;
}

template <class S, class Exec, class Real>
double KokkosSolver<S, Exec, Real>::boundary_flow(CellId id) const {
  if (!is_boundary(id) || id >= next_id_)
    throw std::invalid_argument("lattiflow::boundary_flow: id " + std::to_string(int(id)) +
                                " is not a registered boundary");
  detail::require_flow(table_host_(id).type, id, "boundary_flow");
  return link_sums(id, {0.0, 0.0, 0.0}, "boundary_flow")[6];
}

template <class S, class Exec, class Real>
std::array<double, 7> KokkosSolver<S, Exec, Real>::link_sums(CellId id, std::array<double, 3> centre,
                                                             const char* call) const {
  no_phase(call);
  if (shape_.num_links() > 0)
    throw std::logic_error("lattiflow::" + std::string(call) + ": not available with the links of a shape "
                           "(set_shape_links)");
  using Fn = MomentumExchange<S, Real, FView, FlagView, TableView, LinkIdx, LinkQ>;
  Fn fn{7, f_, flags_, table_, link_row_, link_q_, id, cfg_.nx, cfg_.ny, cfg_.nz,
        {centre[0], centre[1], centre[2]}, bc_u_, openings_ ? 1.0 : 0.0};
  std::array<double, 7> out{};
  Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> res(out.data(),
                                                                                        7);
  Kokkos::parallel_reduce("lattiflow::momentum_exchange",
                          Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, cells_), fn,
                          res);
  Kokkos::fence();
  return out;
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::dirs() -> detail::Directions {
  detail::Directions d;
  d.q = S::Q;
  for (int i = 0; i < S::Q; ++i) d.c.push_back({S::cx(i), S::cy(i), S::cz(i)});
  return d;
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::add_body(const detail::Raster& r, const GeometryOptions& o) -> CellId {
  if (r.inside.empty())
    throw std::invalid_argument("lattiflow::add_geometry: the body covers no cell centre (check "
                                "its placement and size)");
  if (o.fluid_inside && r.inside.size() == std::size_t(cells_))
    throw std::invalid_argument("lattiflow::add_geometry: the shape holds no cell centre (check its "
                                "placement and size)");
  const CellId id = add_boundary({BoundaryType::Wall});
  if (ids_host_.empty()) ids_host_.assign(std::size_t(cells_), kFluid);
  for (std::int64_t c : r.inside) ids_host_[std::size_t(c)] = id;
  if (o.fluid_inside) vessel_ = id;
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
  ids_changed();
  return id;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::ids_changed() {
  long long fluid = 0, special = 0;
  for (CellId c : ids_host_) {
    if (c != kFluid) ++special;
    if (!is_boundary(c)) ++fluid;
  }
  fluid_cells_ = fluid;
  has_boundaries_ = special > 0 || ice_.on;  // ice: cells freeze later, also where no cell is ice at the start
  upload_ids();
  upload_links();
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::mark_opening(CellId id, const Opening& opening) {
  if (!is_boundary(id) || id >= next_id_)
    throw std::invalid_argument("lattiflow::mark_opening: id " + std::to_string(int(id)) +
                                " was not returned by add_boundary()");
  const Opening o = detail::checked_opening(opening, S::dim);
  const std::array<int, 3> n{cfg_.nx, cfg_.ny, cfg_.nz};
  const auto index = [&](int x, int y, int z) { return (std::size_t(x) * n[1] + y) * n[2] + z; };
  const auto centre = [](int x, int y, int z) {
    return std::array<double, 3>{x + 0.5, y + 0.5, S::dim == 3 ? z + 0.5 : 0.0};
  };
  std::vector<std::size_t> cells, wall;
  bool fluid = false;  // in front of the opening
  for (int x = 0; x < n[0]; ++x)
    for (int y = 0; y < n[1]; ++y)
      for (int z = 0; z < n[2]; ++z) {
        const auto kind = detail::opening_cell(o, centre(x, y, z));
        if (kind == detail::OpeningCell::Wall) wall.push_back(index(x, y, z));
        if (kind != detail::OpeningCell::Opening) continue;
        cells.push_back(index(x, y, z));
        for (int i = 1; i < S::Q && !fluid; ++i) {
          const int a = x + S::cx(i), b = y + S::cy(i), c = z + S::cz(i);
          fluid = a >= 0 && b >= 0 && c >= 0 && a < n[0] && b < n[1] && c < n[2] && !ids_host_.empty() &&
                  !is_boundary(ids_host_[index(a, b, c)]) &&
                  detail::before_opening(o, centre(a, b, c)) > detail::kOpeningEdge;
        }
      }
  if (!fluid) detail::opening_without_fluid();
  openings_ = true;
  for (std::size_t c : cells) ids_host_[c] = id;
  for (std::size_t c : wall)
    if (!is_boundary(ids_host_[c])) ids_host_[c] = vessel_;
  // The links into these cells ended at the wall of the vessel.
  for (const auto& [cell, row] : link_rows_) {
    const int x = int(cell / (std::int64_t(n[1]) * n[2])), y = int((cell / n[2]) % n[1]), z = int(cell % n[2]);
    for (int i = 1; i < S::Q; ++i)
      if (link_qs_[row][i] >= 0 &&
          ids_host_[index(wrap(x + S::cx(i), n[0]), wrap(y + S::cy(i), n[1]), wrap(z + S::cz(i), n[2]))] == id)
        link_qs_[row][i] = -1.0f;
  }
  ids_changed();
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::upload_links() {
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

template <class S, class Exec, class Real>
bool KokkosSolver<S, Exec, Real>::uses_ibm(const GeometryOptions& o) {
  if (o.method == WallMethod::IBM) return true;
  if (!moving(o)) return false;
  if (o.method == WallMethod::Auto) return true;
  throw std::invalid_argument("lattiflow::add_geometry: a moving body needs WallMethod::IBM (or "
                              "Auto)");
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_motion(BodyState& s, std::array<double, 3> v,
    std::array<double, 3> w) {
  for (int a = 0; a < 3; ++a) {
    s.V[a] = (S::dim == 2 && a == 2) ? 0.0 : v[a];
    s.W[a] = (S::dim == 2 && a < 2) ? 0.0 : w[a];
  }
  step_rotation(s);
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::ibm_body(CellId id, const char* what) const -> const IbmBody& {
  for (const auto& b : ibm_)
    if (b.id == id) return b;
  throw std::invalid_argument(std::string("lattiflow::") + what + ": id " + std::to_string(int(id)) +
                              " is not a body added with the immersed boundary method");
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::add_ibm_body(const MarkerSet& ms, const std::vector<std::array<double, 3>>& cells,
    const ShapeMass& shape, const GeometryOptions& o) -> CellId {
  if (ms.pos.empty()) throw std::invalid_argument("lattiflow::add_geometry: the body has no surface");
  check_spring(o, S::dim);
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
  for (int a = 0; a < 3; ++a) b.s.c[a] = o.density > 0 ? shape.c[a] : b.s.c[a] / area;
  for (const auto& p : ms.pos)
    b.radius = std::max(b.radius, std::hypot(p[0] - b.s.c[0], p[1] - b.s.c[1],
                                             S::dim == 3 ? p[2] - b.s.c[2] : 0.0));
  set_motion(b.s, o.velocity, o.angular_velocity);
  b.volume = double(cells.size());
  if (o.moved_by_flow()) {  // the points of the fluid inside: spring_coupling.hpp
    b.inside = MView("lattiflow::ibm_inside", cells.size());
    auto h = Kokkos::create_mirror_view(b.inside);
    for (std::size_t p = 0; p < cells.size(); ++p)
      for (int a = 0; a < 3; ++a) h(p, a) = a < S::dim ? cells[p][a] - b.s.c[a] : 0.0;
    Kokkos::deep_copy(b.inside, h);
    MarkerSet inner;
    add_inner_markers(inner, cells, S::dim);
    pos.insert(pos.end(), inner.pos.begin(), inner.pos.end());
    w.insert(w.end(), inner.weight.begin(), inner.weight.end());
    body.resize(pos.size(), int(ibm_.size()));
  }
  for (int a = 0; a < 3; ++a) b.v_last[a] = b.s.V[a];
  for (int a = 0; a < 3; ++a) b.c0[a] = b.s.c[a];
  if (o.moved_by_flow()) set_spring(b, o.spring);
  if (o.density > 0) b.dyn.set_free(o.density, shape, S::dim, 1.0);
  ibm_.push_back(b);
  upload_markers(pos, w, body);
  return b.id;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_spring(IbmBody& b, const SpringMount& sp) {
  b.spring = true;
  has_springs_ = true;
  b.dyn.m = sp.mass;
  b.dyn.k = sp.stiffness;
  b.dyn.c = 2 * sp.damping * std::sqrt(sp.stiffness * sp.mass);
  b.dyn.I[2][2] = sp.inertia;
  b.dyn.kt = sp.torsion;
  b.dyn.ct = 2 * sp.damping * std::sqrt(sp.torsion * sp.inertia);
  for (int a = 0; a < 3; ++a) {
    b.dyn.free[a] = sp.mass > 0 && sp.dof[a] && a < S::dim;
    b.dyn.free[3 + a] = sp.inertia > 0 && a == 2;
    b.dyn.v[a] = b.s.V[a];
    b.dyn.w[a] = b.s.W[a];
  }
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::upload_markers(const std::vector<std::array<double, 3>>& pos,
    const std::vector<double>& w,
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
  if (ib_field_[0].extent(0) == 0)  // else move_porous() has made it
    for (auto& f : ib_field_) f = CView("lattiflow::ibm_field", cfg_.nx, cfg_.ny, cfg_.nz);
  const int nmom = has_springs_ ? 7 : 4;
  if (int(ib_mom_.extent(3)) != nmom)
    ib_mom_ = FView("lattiflow::ibm_moments", cfg_.nx, cfg_.ny, cfg_.nz, nmom);
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::ibm_forcing(const ForcingT& F) {
  for (std::size_t b = 0; b < ibm_.size(); ++b) {
    IbmBody& body = ibm_[b];
    ib_state_host_(b) = body.s;
    for (int a = 0; a < 3; ++a) {
      body.inertia[a] = body.volume * (body.s.V[a] - body.v_last[a]);
      body.v_last[a] = body.s.V[a];
    }
  }
  Kokkos::deep_copy(ib_state_, ib_state_host_);
  for (auto& f : ib_field_) Kokkos::deep_copy(Exec(), f, Real(0));  // with Exec(): no fence
  Kokkos::deep_copy(Exec(), ib_force_, 0.0);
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
                                 size[1], cfg_.nx, cfg_.ny, cfg_.nz, has_springs_});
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
  if (has_springs_) spring_step();
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::ibm_move() {
  Kokkos::deep_copy(ib_pos_used_, ib_pos_);
  Kokkos::parallel_for("lattiflow::ibm_move", Kokkos::RangePolicy<Exec>(0, int(ib_pos_.extent(0))),
                       IbmMove<MView, IView, BView>{ib_pos_, ib_body_, ib_state_});
  for (auto& b : ibm_)
    for (int a = 0; a < 3; ++a) {
      b.s.c[a] += b.s.V[a];
      if (!(std::abs(b.s.c[a]) < 1e8))  // also NaN
        throw std::runtime_error("lattiflow::Solver::run: the position of the immersed body " +
                                 std::to_string(int(b.id)) +
                                 " is not finite any more: the run or the motion of the body is "
                                 "unstable (light spring-mounted bodies: docs/methods.md 13.1)");
    }
  for (auto& b : ibm_)
    if (b.spring) own_velocity(b);
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::spring_step() {
  if (ib_unit_[0].extent(0) == 0)
    for (auto& f : ib_unit_) f = CView("lattiflow::ibm_unit_field", cfg_.nx, cfg_.ny, cfg_.nz);
  const auto clear = [&] {
    for (auto& f : ib_unit_) Kokkos::deep_copy(Exec(), f, Real(0));
  };
  std::vector<SpringInStep<MView>> springs;
  for (std::size_t b = 0; b < ibm_.size(); ++b)
    if (ibm_[b].spring) springs.push_back({int(b), &ibm_[b].dyn, ibm_[b].s, ibm_[b].inside});
  std::vector<IbmReach> all;
  for (const IbmBody& b : ibm_) all.push_back({int(b.id), {b.s.c[0], b.s.c[1], b.s.c[2]}, b.radius});
  const int n[3] = {cfg_.nx, cfg_.ny, cfg_.nz};
  spring_coupling<S::dim, Exec, Real>(ib_mom_, ib_field_, ib_unit_, clear, ib_pos_, ib_force_, ib_dforce_,
                                      ib_unit_force_, ib_w_, ib_body_, ib_state_, ib_state_host_, n,
                                      gravity(), all, springs);
  for (const auto& s : springs) {
    IbmBody& body = ibm_[s.body];
    BodyRecord rec;
    body.dyn.angle(S::dim, rec.angle);
    for (int a = 0; a < 3; ++a) {
      if (body.dyn.free[a]) {
        body.s.V[a] = s.dx[a];
        body.inertia[a] = s.inertia[a];
      }
      if (body.dyn.free[3 + a]) body.s.W[a] = s.dx[3 + a];
      rec.angular_velocity[a] = body.dyn.free[3 + a] ? body.dyn.w[a] : body.s.W[a];
      rec.torque[a] = s.F[3 + a] + s.inertia[3 + a];
      rec.displacement[a] = body.s.c[a] + body.s.V[a] - body.c0[a];
      rec.velocity[a] = body.dyn.free[a] ? body.dyn.v[a] : body.s.V[a];
      rec.force[a] = s.F[a] + body.inertia[a];
    }
    step_rotation(body.s);
    body.history.push_back(rec);
  }
  for (std::size_t b = 0; b < ibm_.size(); ++b) ib_state_host_(b) = ibm_[b].s;
  Kokkos::deep_copy(ib_state_, ib_state_host_);
}

template <class S, class Exec, class Real>
std::array<double, 6> KokkosSolver<S, Exec, Real>::ibm_force(int b, std::array<double, 3> centre) const {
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

template <class S, class Exec, class Real>
std::array<double, 6> KokkosSolver<S, Exec, Real>::porous_force(CellId id, std::array<double,
    3> centre) const {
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

}  // namespace lattiflow::detail
