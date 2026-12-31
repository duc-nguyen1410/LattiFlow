// KokkosSolver: flat ice, a wall whose temperature and salinity follow from the melting there (cell/flat_ice.hpp).
// Included at the end of solver_impl.hpp.
#pragma once

#include "lattiflow/detail/cell/flat_ice.hpp"
#include "lattiflow/detail/uniform/solver_impl.hpp"

namespace lattiflow::detail {

// The two scalars in the cell beside a link (see the loops of cell/flat_ice.hpp).
template <class SS, class Layout, class FView, class CView, class List>
struct FlatIceCell {
  struct At {
    int x, y, z, i;
  };
  List links;
  FView h;  // populations of the temperature
  CView c;  // salinity
  FineCells<SS::dim, CView> fine;  // on its own cells, or empty
  int nx, ny, nz;
  bool salt = false;
  double a_s = 0, d_t = 0;
  KOKKOS_FUNCTION At at(index_t j) const {
    At p;
    cell_coords<Layout>(links(j) / SS::Q, nx, ny, nz, p.x, p.y, p.z);
    p.i = int(links(j) % SS::Q);
    return p;
  }
  KOKKOS_FUNCTION int r() const { return fine.r; }
  KOKKOS_FUNCTION double a_t(const At& p) const { return 2 * SS::w(p.i); }
  KOKKOS_FUNCTION auto& out(const At& p) const { return h(p.x, p.y, p.z, SS::opp(p.i)); }
  KOKKOS_FUNCTION double theta(const At& p) const { return double(out(p)) / SS::w(p.i); }
  KOKKOS_FUNCTION double warm(const At& p) const {
    double sum = 0;
    for (int i = 0; i < SS::Q; ++i) sum += double(h(p.x, p.y, p.z, i));
    return sum;
  }
  KOKKOS_FUNCTION double sigma(const At& p) const {
    return fine.on() ? fine.side_mean(p.x, p.y, p.z, {-SS::cx(p.i), -SS::cy(p.i), -SS::cz(p.i)}) : double(c(p.x, p.y, p.z));
  }
  template <class F>
  KOKKOS_FUNCTION void side(const CView& q, const At& p, const F& f) const {
    FineCells<SS::dim, CView>{q, fine.r}.side(p.x, p.y, p.z, {-SS::cx(p.i), -SS::cy(p.i), -SS::cz(p.i)}, f);
  }
};

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::add_ice(const Ice& p, CellId wall) {
  add_flat_ice(flat_ice_, p, wall, next_id_, [&] { check_flat_ice("add_ice"); });
  flat_ice_known_ = false;
  fluxes_.ran = -1;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::check_flat_ice(const char* call) const {
  const bool adjoint = adj_.active() || sadj_.active() || shape_.active();
  detail::check_flat_ice(flat_ice_, [&](int s) -> const ScalarField& { return field(s, call); }, table_host_, call,
                         ice_.on ? "ice of a region (add_ice)" : phase_on_ ? "a phase field" : adjoint ? "the adjoint" : nullptr);
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::find_flat_ice() {
  if (flat_ice_known_) return;
  const FlagView flags = flags_;
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  for (auto& w : flat_ice_) {
    const CellId id = w.id;
    w.links = list_cells<Exec, IndexList>(
        "lattiflow::flat_ice_links", cells_ * SS::Q, KOKKOS_LAMBDA(const index_t k) {
          const int i = int(k % SS::Q);
          if (i == 0) return false;
          int x, y, z, xs, ys, zs;
          cell_coords<Layout>(k / SS::Q, nx, ny, nz, x, y, z);
          if (is_boundary(flags(x, y, z))) return false;
          Upstream<SS>(x, y, z, nx, ny, nz)(i, xs, ys, zs);
          return flags(xs, ys, zs) == id;
        });
    w.resize();
  }
  flat_ice_known_ = true;
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::flat_ice_cell(const FlatIce<DeviceT>& w) const {
  FlatIceCell<SS, Layout, FView, CView, IndexList> cell{
      w.links, scalars_[w.ice.temperature].h, CView(), {CView(), 1}, cfg_.nx, cfg_.ny, cfg_.nz};
  if (w.ice.salt >= 0) {
    const ScalarField& c = scalars_[w.ice.salt];
    if (c.fine.data()) cell.fine = {c.fine, fine_.r};
    cell.c = c.c;
    cell.salt = true;
    cell.a_s = 2 * c.diffusivity * cell.fine.r;
    cell.d_t = 2 * scalars_[w.ice.temperature].diffusivity;
  }
  return cell;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::flat_ice_start() {
  for (auto& w : flat_ice_) detail::flat_ice_start<Exec>(w, flat_ice_cell(w));
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::flat_ice_heat() {
  for (auto& w : flat_ice_) detail::flat_ice_heat<Exec>(w, flat_ice_cell(w));
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::flat_ice_salt(int s, const CView& q, int m) const {
  for (const auto& w : flat_ice_)
    if (w.ice.salt == s) detail::flat_ice_salt<Exec>(w, flat_ice_cell(w), q, m);
}

template <class S, class Exec, class Real>
double KokkosSolver<S, Exec, Real>::flat_ice_flux(CellId id, int s, bool now) const {
  const auto* w = flat_ice_at(flat_ice_, id);
  if (!w || (s != w->ice.temperature && s != w->ice.salt)) return 0.0;
  return detail::flat_ice_flux<Exec>(*w, flat_ice_cell(*w), s == w->ice.temperature, now);
}

template <class S, class Exec, class Real>
std::vector<double> KokkosSolver<S, Exec, Real>::melting_rate(CellId id) {
  const auto* w = flat_ice_at(flat_ice_, id);
  if (!w)
    throw std::invalid_argument("lattiflow::melting_rate: boundary " + std::to_string(int(id)) + " is not flat ice (add_ice)");
  find_flat_ice();
  const FlatIceNow next(*w, flat_ice_cell(*w));
  std::vector<double> out(static_cast<std::size_t>(cells_));
  ScalarView d("lattiflow::melting_rate", cfg_.nx, cfg_.ny, cfg_.nz);
  Kokkos::parallel_for(
      "lattiflow::melting_rate", flat_ice_links<Exec>(*w), KOKKOS_LAMBDA(const index_t j) {
        const auto p = next.cell.at(j);
        Kokkos::atomic_add(&d(p.x, p.y, p.z), next.rate(j, p));
      });
  Kokkos::deep_copy(HostScalar(out.data(), cfg_.nx, cfg_.ny, cfg_.nz), d);
  return out;
}

}  // namespace lattiflow::detail
