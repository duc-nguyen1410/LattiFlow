// KokkosSolver: flat ice, a wall whose temperature and salinity follow from the melting there (cell/flat_ice.hpp).
// Included at the end of solver_impl.hpp.
#pragma once

#include "lattiflow/detail/cell/flat_ice.hpp"
#include "lattiflow/detail/uniform/solver_impl.hpp"

namespace lattiflow::detail {

// The two scalars in the cell beside link j.
template <class SS, class Layout, class FView, class CView, class List>
struct FlatIceCell {
  List links;
  FView h;                         // populations of the temperature
  CView c;                         // salinity, or empty
  FineCells<SS::dim, CView> fine;  // on its own cells, or empty
  double a_s;                      // 2 D r
  int nx, ny, nz;
  KOKKOS_FUNCTION int at(index_t j, int& x, int& y, int& z) const {
    cell_coords<Layout>(links(j) / SS::Q, nx, ny, nz, x, y, z);
    return int(links(j) % SS::Q);
  }
  KOKKOS_FUNCTION double a_t(int i) const { return 2 * SS::w(i); }
  KOKKOS_FUNCTION double theta(int x, int y, int z, int i) const { return double(h(x, y, z, SS::opp(i))) / SS::w(i); }
  KOKKOS_FUNCTION double salinity(int x, int y, int z, int i, const FlatIceLaw& law) const {
    if (c.data() == nullptr) return 0;
    const double sigma = fine.on() ? fine.side_mean(x, y, z, {-SS::cx(i), -SS::cy(i), -SS::cz(i)}) : double(c(x, y, z));
    return law.salinity(a_t(i), theta(x, y, z, i), a_s, sigma);
  }
};

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::add_ice(const Ice& p, CellId wall) {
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

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::check_flat_ice(const char* call) const {
  const auto need = [&](bool ok, const char* what) {
    if (!ok) throw std::logic_error("lattiflow::" + std::string(call) + ": flat ice " + what);
  };
  for (const auto& w : flat_ice_) {
    const ScalarField& T = field(w.ice.temperature, call);
    need(!T.fv, "needs a temperature of ScalarScheme::Lattice");
    need(T.prandtl == 0.0, "does not work with an eddy diffusivity (turbulent_prandtl) yet");
    if (w.ice.salt >= 0) {
      const ScalarField& c = field(w.ice.salt, call);
      need(c.fv, "needs a salt of a finite-volume scheme (ScalarScheme::Weno5, Muscl, ...)");
      need(c.prandtl == 0.0, "does not work with an eddy diffusivity (turbulent_prandtl) yet");
    }
    need(!ice_.on, "and ice of a region (add_ice) do not work together yet");
    need(!phase_on_, "does not work with a phase field");
    need(!adj_.active() && !sadj_.active() && !shape_.active(), "does not work with the adjoint");
    check_flat_ice_wall(w.ice, w.id, table_host_(w.id), call);
  }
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
      w.links, scalars_[w.ice.temperature].h, CView(), {CView(), 1}, 0.0, cfg_.nx, cfg_.ny, cfg_.nz};
  if (w.ice.salt >= 0) {
    const ScalarField& c = scalars_[w.ice.salt];
    if (c.fine.data()) cell.fine = {c.fine, fine_.r};
    cell.c = c.c;
    cell.a_s = 2 * c.diffusivity * cell.fine.r;
  }
  return cell;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::flat_ice_start() {
  find_flat_ice();
  for (const auto& w : flat_ice_) {
    const auto cell = flat_ice_cell(w);
    const auto law = w.law();
    const auto salt = w.salt, melted = w.melted;
    Kokkos::parallel_for(
        "lattiflow::flat_ice_start", FvRange(0, index_t(w.links.extent(0))), KOKKOS_LAMBDA(const index_t j) {
          int x, y, z;
          const int i = cell.at(j, x, y, z);
          salt(j) = cell.salinity(x, y, z, i, law);
          melted(j) = 0;
        });
  }
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::flat_ice_heat() {
  for (const auto& w : flat_ice_) {
    const auto cell = flat_ice_cell(w);
    const auto law = w.law();
    const auto salt = w.salt, melted = w.melted, rate = w.rate;
    Kokkos::parallel_for(
        "lattiflow::flat_ice_heat", FvRange(0, index_t(w.links.extent(0))), KOKKOS_LAMBDA(const index_t j) {
          int x, y, z;
          const int i = cell.at(j, x, y, z);
          rate(j) = law.rate(cell.a_t(i), cell.theta(x, y, z, i), salt(j));
          melted(j) += rate(j);
          cell.h(x, y, z, SS::opp(i)) -= Real(law.latent * rate(j));
        });
  }
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::flat_ice_salt(int s, const CView& q, int m) const {
  for (const auto& w : flat_ice_) {
    if (w.ice.salt != s) continue;
    const auto cell = flat_ice_cell(w);
    const int r = cell.fine.r;
    const FineCells<S::dim, CView> to{q, r};
    const auto salt = w.salt, melted = w.melted;
    Kokkos::parallel_for(
        "lattiflow::flat_ice_salt", FvRange(0, index_t(w.links.extent(0))), KOKKOS_LAMBDA(const index_t j) {
          int x, y, z;
          const int i = cell.at(j, x, y, z);
          const Real more = Real(-r * salt(j) * melted(j) / m);
          to.side(x, y, z, {-SS::cx(i), -SS::cy(i), -SS::cz(i)},
                  [&](Real& value) { Kokkos::atomic_add(&value, more); });  // a cell in an edge is beside two walls
        });
  }
}

template <class S, class Exec, class Real>
double KokkosSolver<S, Exec, Real>::flat_ice_flux(CellId id, int s, bool now) const {
  const auto* w = flat_ice_at(flat_ice_, id);
  if (!w || (s != w->ice.temperature && s != w->ice.salt)) return 0.0;
  const auto cell = flat_ice_cell(*w);
  const auto law = w->law();
  const bool heat = s == w->ice.temperature;
  const auto salt = w->salt, melted = w->melted, rate = w->rate;
  double sum = 0;
  Kokkos::parallel_reduce(
      "lattiflow::flat_ice_flux", FvRange(0, index_t(w->links.extent(0))),
      KOKKOS_LAMBDA(const index_t j, double& acc) {
        if (!now) {
          acc -= heat ? law.latent * rate(j) : salt(j) * melted(j);
          return;
        }
        int x, y, z;
        const int i = cell.at(j, x, y, z);
        const double c = cell.salinity(x, y, z, i, law);
        acc -= (heat ? law.latent : c) * law.rate(cell.a_t(i), cell.theta(x, y, z, i), c);
      },
      sum);
  return sum;
}

template <class S, class Exec, class Real>
std::vector<double> KokkosSolver<S, Exec, Real>::melting_rate(CellId id) {
  const auto* w = flat_ice_at(flat_ice_, id);
  if (!w)
    throw std::invalid_argument("lattiflow::melting_rate: boundary " + std::to_string(int(id)) + " is not flat ice (add_ice)");
  find_flat_ice();
  const auto cell = flat_ice_cell(*w);
  const auto law = w->law();
  std::vector<double> out(static_cast<std::size_t>(cells_));
  ScalarView d("lattiflow::melting_rate", cfg_.nx, cfg_.ny, cfg_.nz);
  Kokkos::parallel_for(
      "lattiflow::melting_rate", FvRange(0, index_t(w->links.extent(0))), KOKKOS_LAMBDA(const index_t j) {
        int x, y, z;
        const int i = cell.at(j, x, y, z);
        Kokkos::atomic_add(&d(x, y, z), law.rate(cell.a_t(i), cell.theta(x, y, z, i), cell.salinity(x, y, z, i, law)));
      });
  Kokkos::deep_copy(HostScalar(out.data(), cfg_.nx, cfg_.ny, cfg_.nz), d);
  return out;
}

}  // namespace lattiflow::detail
