// RefinedKokkosSolver: flat ice, as uniform/solver_flat_ice.hpp, on every level. The melting rate (cells per step) is a
// velocity, so its formula is that of one grid with the diffusivity of the level.
// Included at the end of refined_impl.hpp.
#pragma once

#include "lattiflow/detail/cell/flat_ice.hpp"
#include "lattiflow/detail/refined/refined_impl.hpp"

namespace lattiflow::detail {

// The two scalars in the cell beside link j.
template <class Shape, class FineShape, class SS, int B, class FView, class List>
struct RefinedFlatIceCell {
  List links;
  FView h;               // populations of the temperature
  FView c;               // salinity, or empty
  CutBlock<SS::dim, B> cut;  // its cells: r per side of a cell of the flow
  double a_s;            // 2 D r
  KOKKOS_FUNCTION int at(index_t j, int (&x)[3], int& b) const {
    const index_t cell = links(j) / SS::Q;
    b = int(cell / Shape::interior);
    Shape::coords(int(cell - index_t(b) * Shape::interior), x[0], x[1], x[2]);
    return int(links(j) % SS::Q);
  }
  // f(block, place in it) for the cells of the salt at the face towards the wall
  template <class F>
  KOKKOS_FUNCTION void side(const int (&x)[3], int b, int i, const F& f) const {
    const int o[3] = {-SS::cx(i), -SS::cy(i), -SS::cz(i)}, r = cut.r;
    cut.each(x[0], x[1], x[2], b, [&](int part, const int (&q)[3], const int (&m)[3]) {
      for (int a = 0; a < SS::dim; ++a)
        if (o[a] != 0 && m[a] != (o[a] > 0 ? r - 1 : 0)) return;
      f(part, q);
    });
  }
  KOKKOS_FUNCTION double a_t(int i) const { return 2 * SS::w(i); }
  KOKKOS_FUNCTION double theta(const int (&x)[3], int b, int i) const {
    return double(h(Shape::index(x[0], x[1], x[2]), SS::opp(i), b)) / SS::w(i);
  }
  KOKKOS_FUNCTION double salinity(const int (&x)[3], int b, int i, const FlatIceLaw& law) const {
    if (c.data() == nullptr) return 0;
    double sum = 0;
    int n = 0;
    side(x, b, i, [&](int part, const int (&q)[3]) { sum += double(c(FineShape::index(q[0], q[1], q[2]), 0, part)), ++n; });
    return law.salinity(a_t(i), theta(x, b, i), a_s, sum / n);
  }
};

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::add_ice(const Ice& p, CellId wall) {
  require_built("add_ice");
  detail::check_flat_ice(p);
  if (!is_boundary(wall) || wall >= next_id_)
    throw std::invalid_argument("lattiflow::add_ice: id " + std::to_string(int(wall)) + " is not a registered boundary");
  if (flat_ice_at(flat_ice_, wall))
    throw std::invalid_argument("lattiflow::add_ice: boundary " + std::to_string(int(wall)) + " is flat ice already");
  FlatIce<DeviceT> w;
  w.id = wall;
  w.ice = p;
  flat_ice_.push_back(w);
  try {
    check_flat_ice("add_ice");
  } catch (...) {
    flat_ice_.pop_back();
    throw;
  }
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::check_flat_ice(const char* call) const {
  const auto need = [&](bool ok, const char* what) {
    if (!ok) throw std::logic_error("lattiflow::" + std::string(call) + ": flat ice " + what);
  };
  for (const auto& w : flat_ice_) {
    const ScalarInfo& T = info(w.ice.temperature, call);
    need(!T.fv, "needs a temperature of ScalarScheme::Lattice");
    need(T.prandtl == 0.0, "does not work with an eddy diffusivity (turbulent_prandtl) yet");
    if (w.ice.salt >= 0) {
      const ScalarInfo& c = info(w.ice.salt, call);
      need(c.fv, "needs a salt of a finite-volume scheme (ScalarScheme::Weno5, Muscl, ...)");
      need(c.prandtl == 0.0, "does not work with an eddy diffusivity (turbulent_prandtl) yet");
    }
    need(!ice_.on, "and ice of a region (add_ice) do not work together yet");
    need(!two_.on, "does not work with a phase field");
    check_flat_ice_wall(w.ice, w.id, table_host_(w.id), call);
  }
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::find_flat_ice() {
  for (Level& l : levels_) {
    l.flat_ice = flat_ice_;
    const FlagView flags = l.flags;
    for (auto& w : l.flat_ice) {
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
      w.resize();
    }
  }
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::flat_ice_cell(int L, const FlatIce<DeviceT>& w) const {
  RefinedFlatIceCell<Shape, typename Weno::Shape, SS, B, FView, IndexList> cell{
      w.links, levels_[L].sc[w.ice.temperature].h, FView(), {1}, 0.0};
  if (w.ice.salt >= 0) {
    const ScalarInfo& c = scalars_[w.ice.salt];
    cell.c = (c.finer > 1 ? finer_.fv : fv_).levels[L].sc.at(w.ice.salt).now;
    cell.cut.r = c.finer;
    cell.a_s = 2 * std::ldexp(c.diffusivity, L) * c.finer;
  }
  return cell;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::flat_ice_start(int L) {
  for (const auto& w : levels_[L].flat_ice) {
    const auto cell = flat_ice_cell(L, w);
    const auto law = w.law();
    const auto salt = w.salt, melted = w.melted;
    Kokkos::parallel_for(
        "lattiflow::refined_flat_ice_start", Policy(0, index_t(w.links.extent(0))), KOKKOS_LAMBDA(const index_t j) {
          int x[3], b;
          const int i = cell.at(j, x, b);
          salt(j) = cell.salinity(x, b, i, law);
          melted(j) = 0;
        });
  }
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::flat_ice_heat(int L) {
  for (const auto& w : levels_[L].flat_ice) {
    const auto cell = flat_ice_cell(L, w);
    const auto law = w.law();
    const auto salt = w.salt, melted = w.melted, rate = w.rate;
    Kokkos::parallel_for(
        "lattiflow::refined_flat_ice_heat", Policy(0, index_t(w.links.extent(0))), KOKKOS_LAMBDA(const index_t j) {
          int x[3], b;
          const int i = cell.at(j, x, b);
          rate(j) = law.rate(cell.a_t(i), cell.theta(x, b, i), salt(j));
          melted(j) += rate(j);
          cell.h(Shape::index(x[0], x[1], x[2]), SS::opp(i), b) -= Real(law.latent * rate(j));
        });
  }
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::flat_ice_salt(int L, int s, const CView& q) const {
  const int m = fv_.levels[L].m;
  for (const auto& w : levels_[L].flat_ice) {
    if (w.ice.salt != s) continue;
    const auto cell = flat_ice_cell(L, w);
    const auto salt = w.salt, melted = w.melted;
    Kokkos::parallel_for(
        "lattiflow::refined_flat_ice_salt", Policy(0, index_t(w.links.extent(0))), KOKKOS_LAMBDA(const index_t j) {
          int x[3], b;
          const int i = cell.at(j, x, b);
          const Real more = Real(-cell.cut.r * salt(j) * melted(j) / m);
          cell.side(x, b, i, [&](int part, const int (&c)[3]) {
            Kokkos::atomic_add(&q(Shape::index(c[0], c[1], c[2]), part), more);
          });
        });
  }
}

template <class S, class Exec, class Real, int B>
double RefinedKokkosSolver<S, Exec, Real, B>::flat_ice_flux(int L, CellId id, int s, bool now) const {
  const auto* w = flat_ice_at(levels_[L].flat_ice, id);
  if (!w || (s != w->ice.temperature && s != w->ice.salt)) return 0.0;
  const auto cell = flat_ice_cell(L, *w);
  const auto law = w->law();
  const bool heat = s == w->ice.temperature;
  const auto salt = w->salt, melted = w->melted, rate = w->rate;
  double sum = 0;
  Kokkos::parallel_reduce(
      "lattiflow::refined_flat_ice_flux", Policy(0, index_t(w->links.extent(0))),
      KOKKOS_LAMBDA(const index_t j, double& acc) {
        if (!now) {
          acc -= heat ? law.latent * rate(j) : salt(j) * melted(j);
          return;
        }
        int x[3], b;
        const int i = cell.at(j, x, b);
        const double c = cell.salinity(x, b, i, law);
        acc -= (heat ? law.latent : c) * law.rate(cell.a_t(i), cell.theta(x, b, i), c);
      },
      sum);
  return sum;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::melting_values(int L, CellId id, const ValuesView& d) const {
  const auto* w = flat_ice_at(levels_[L].flat_ice, id);
  const auto cell = flat_ice_cell(L, *w);
  const auto law = w->law();
  Kokkos::parallel_for(
      "lattiflow::refined_melting_rate", Policy(0, index_t(w->links.extent(0))), KOKKOS_LAMBDA(const index_t j) {
        int x[3], b;
        const int i = cell.at(j, x, b);
        const int r = int(cell.links(j) / SS::Q - index_t(b) * Shape::interior);
        Kokkos::atomic_add(&d(b, r, 0), law.rate(cell.a_t(i), cell.theta(x, b, i), cell.salinity(x, b, i, law)));
      });
}

template <class S, class Exec, class Real, int B>
std::vector<double> RefinedKokkosSolver<S, Exec, Real, B>::melting_rate(CellId id) {
  if (!flat_ice_at(flat_ice_, id))
    throw std::invalid_argument("lattiflow::melting_rate: boundary " + std::to_string(int(id)) + " is not flat ice (add_ice)");
  find_flat_ice();
  return sample(num_levels() - 1, kMelting - int(id));
}

}  // namespace lattiflow::detail
