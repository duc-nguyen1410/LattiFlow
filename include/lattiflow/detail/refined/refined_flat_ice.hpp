// RefinedKokkosSolver: flat ice, as uniform/solver_flat_ice.hpp, on every level. The melting rate (cells per step) is a
// velocity, so its formula is that of one grid with the diffusivity of the level.
// Included at the end of refined_impl.hpp.
#pragma once

#include "lattiflow/detail/cell/flat_ice.hpp"
#include "lattiflow/detail/refined/refined_impl.hpp"

namespace lattiflow::detail {

// The two scalars in the cell beside a link (see the loops of cell/flat_ice.hpp).
template <class Shape, class FvShape, class SS, int B, class FView, class CView, class List>
struct RefinedFlatIceCell {
  struct At {
    int x[3], b, cell, i;  // cell: in the block b
  };
  List links;
  FView h, c;                // populations of the temperature; salinity
  CutBlock<SS::dim, B> cut;  // the cells of the salinity
  bool salt = false;
  double a_s = 0, d_t = 0;
  KOKKOS_FUNCTION At at(index_t j) const {
    At p;
    const index_t k = links(j) / SS::Q;
    p.b = int(k / Shape::interior);
    p.cell = int(k - index_t(p.b) * Shape::interior);
    Shape::coords(p.cell, p.x[0], p.x[1], p.x[2]);
    p.i = int(links(j) % SS::Q);
    return p;
  }
  // f(part of the block, place in it) for the cells of the salt at the face towards the wall
  template <class F>
  KOKKOS_FUNCTION void at_face(const At& p, const F& f) const {
    const int o[3] = {-SS::cx(p.i), -SS::cy(p.i), -SS::cz(p.i)}, n = cut.r;
    for (int k = 0; k < cut.parts(); ++k) {
      const int m[3] = {k % n, k / n % n, k / (n * n)};
      int q[3] = {p.x[0], p.x[1], p.x[2]};
      bool there = true;
      for (int a = 0; a < SS::dim; ++a) {
        there = there && (o[a] == 0 || m[a] == (o[a] > 0 ? n - 1 : 0));
        q[a] = n * p.x[a] + m[a];
      }
      if (!there) continue;
      const int part = cut.part_of(p.b, q);
      f(part, q);
    }
  }
  KOKKOS_FUNCTION int r() const { return cut.r; }
  KOKKOS_FUNCTION double a_t(const At& p) const { return 2 * SS::w(p.i); }
  KOKKOS_FUNCTION auto& out(const At& p) const { return h(Shape::index(p.x[0], p.x[1], p.x[2]), SS::opp(p.i), p.b); }
  KOKKOS_FUNCTION double theta(const At& p) const { return double(out(p)) / SS::w(p.i); }
  KOKKOS_FUNCTION double warm(const At& p) const {
    double sum = 0;
    for (int i = 0; i < SS::Q; ++i) sum += double(h(Shape::index(p.x[0], p.x[1], p.x[2]), i, p.b));
    return sum;
  }
  KOKKOS_FUNCTION double sigma(const At& p) const {
    double sum = 0;
    int n = 0;
    at_face(p, [&](int part, const int (&q)[3]) { sum += double(c(FvShape::index(q[0], q[1], q[2]), 0, part)), ++n; });
    return sum / n;
  }
  template <class F>
  KOKKOS_FUNCTION void side(const CView& to, const At& p, const F& f) const {
    at_face(p, [&](int part, const int (&q)[3]) { f(to(Shape::index(q[0], q[1], q[2]), part)); });
  }
};

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::add_ice(const Ice& p, CellId wall) {
  require_built("add_ice");
  add_flat_ice(flat_ice_, p, wall, next_id_, [&] { check_flat_ice("add_ice"); });
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::check_flat_ice(const char* call) const {
  detail::check_flat_ice(flat_ice_, [&](int s) -> const ScalarInfo& { return info(s, call); }, table_host_, call,
                         ice_.on ? "ice of a region (add_ice)" : two_.on ? "a phase field" : nullptr);
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::find_flat_ice() {
  for (Level& l : levels_) {
    auto found = flat_ice_;
    const FlagView flags = l.flags;
    for (auto& w : found) {
      const CellId id = w.id;
      w.links = list_cells<Exec, IndexList>(
          "lattiflow::refined_flat_ice_links", Shape::interior * index_t(l.nblocks) * SS::Q,
          KOKKOS_LAMBDA(const index_t k) {
            const int i = int(k % SS::Q), b = int(k / SS::Q / Shape::interior);
            if (i == 0) return false;
            int x, y, z;
            Shape::coords(int(k / SS::Q - index_t(b) * Shape::interior), x, y, z);
            const int p = Shape::index(x, y, z);
            return !is_boundary(flags(p, b)) && flags(p + Shape::up(SS::cx(i), SS::cy(i), SS::cz(i)), b) == id;
          });
      const auto* known = flat_ice_at(l.flat_ice, id);
      if (!known || !same_links<Exec>(known->links, w.links)) {
        w.resize();
        continue;
      }
      w = *known;  // with the last step
      w.ice = flat_ice_at(flat_ice_, id)->ice;
    }
    l.flat_ice = std::move(found);
  }
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::flat_ice_cell(int L, const FlatIce<DeviceT>& w) const {
  RefinedFlatIceCell<Shape, typename Weno::Shape, SS, B, FView, CView, IndexList> cell{
      w.links, levels_[L].sc[w.ice.temperature].h, FView(), {1}};
  if (w.ice.salt >= 0) {
    const ScalarInfo& c = scalars_[w.ice.salt];
    cell.c = (c.finer > 1 ? finer_.fv : fv_).levels[L].sc.at(w.ice.salt).now;
    cell.cut.r = c.finer;
    cell.salt = true;
    cell.a_s = 2 * std::ldexp(c.diffusivity, L) * c.finer;
    cell.d_t = 2 * std::ldexp(scalars_[w.ice.temperature].diffusivity, L);
  }
  return cell;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::flat_ice_salt(int L, int s, const CView& q) const {
  for (const auto& w : levels_[L].flat_ice)
    if (w.ice.salt == s) detail::flat_ice_salt<Exec>(w, flat_ice_cell(L, w), q, fv_.levels[L].m);
}

template <class S, class Exec, class Real, int B>
double RefinedKokkosSolver<S, Exec, Real, B>::flat_ice_flux(int L, CellId id, int s, bool now) const {
  const auto* w = flat_ice_at(levels_[L].flat_ice, id);
  if (!w || (s != w->ice.temperature && s != w->ice.salt)) return 0.0;
  return detail::flat_ice_flux<Exec>(*w, flat_ice_cell(L, *w), s == w->ice.temperature, now);
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::melting_values(int L, CellId id, const ValuesView& d) const {
  const auto* w = flat_ice_at(levels_[L].flat_ice, id);
  const FlatIceNow next(*w, flat_ice_cell(L, *w));
  Kokkos::parallel_for(
      "lattiflow::refined_melting_rate", flat_ice_links<Exec>(*w), KOKKOS_LAMBDA(const index_t j) {
        const auto p = next.cell.at(j);
        Kokkos::atomic_add(&d(p.b, p.cell, 0), next.rate(j, p));
      });
}

template <class S, class Exec, class Real, int B>
std::vector<double> RefinedKokkosSolver<S, Exec, Real, B>::melting_rate(CellId id, int level) {
  if (!flat_ice_at(flat_ice_, id))
    throw std::invalid_argument("lattiflow::melting_rate: boundary " + std::to_string(int(id)) + " is not flat ice (add_ice)");
  if (level < num_levels() - 1)  // its cells would mix those beside the wall with others
    throw std::invalid_argument("lattiflow::melting_rate: the level must be the finest");
  find_flat_ice();
  return sample(level, kMelting - int(id));
}

}  // namespace lattiflow::detail
