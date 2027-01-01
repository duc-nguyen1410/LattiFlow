// KokkosSolver: what the walls give to the scalars (cell/wall_flux.hpp).
// The functions are declared, with comments, in solver_impl.hpp.
#pragma once

#include "lattiflow/detail/uniform/solver_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real>
template <class Through>
double KokkosSolver<S, Exec, Real>::sum_wall_faces(CellId id, const Through& through, bool with_ice) const {
  const FlagView flags = flags_;
  const CellId ice = with_ice && ice_.on ? ice_.id : kFluid;
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  double sum = 0;
  Kokkos::parallel_reduce(
      "lattiflow::wall_flux", FvRange(0, cells_),
      KOKKOS_LAMBDA(const index_t idx, double& acc) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        if (is_boundary(flags(x, y, z)) && flags(x, y, z) != ice) return;
        const Upstream<SS> up(x, y, z, nx, ny, nz);
        for (int i = 1; i < SS::Q; ++i) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          if (flags(xs, ys, zs) == id) acc += through(x, y, z, i);
        }
      },
      sum);
  return sum;
}

template <class S, class Exec, class Real>
double KokkosSolver<S, Exec, Real>::lattice_wall_flux(CellId id, int s, const FView& h) const {
  const TableView table = table_;
  const Real part = is_ice(s) ? ice_law().part : Real(1);
  return sum_wall_faces(id, KOKKOS_LAMBDA(int x, int y, int z, int i) {
    const auto own = [&](int k) { return Real(h(x, y, z, k)); };
    return double(scalar_boundary<SS, Real>(i, s, table(id), own, part)) - double(own(SS::opp(i)));
  }, true);
}

template <class S, class Exec, class Real>
double KokkosSolver<S, Exec, Real>::fv_wall_flux(CellId id, int s, const CView& c, double dt,
                                                 double eddy) const {
  const TableView table = table_;
  const CView nut = eddy > 0 ? fv_nut_ : CView();
  const Real step = Real(dt), D = Real(scalars_[s].diffusivity), share = Real(eddy);
  if (scalars_[s].fine.data() != nullptr) {  // c: on the finer cells
    const int r = fine_.r;
    const FineCells<S::dim, CView> cells{c, r};
    return sum_wall_faces(id, KOKKOS_LAMBDA(int x, int y, int z, int i) {
      double sum = 0;
      int n = 0;
      cells.side(x, y, z, {-SS::cx(i), -SS::cy(i), -SS::cz(i)}, [&](const Real& value) {
        sum += detail::fv_wall_flux<Real>(table(id), s, value, step * D * r, step), ++n;
      });
      return sum / n;
    });
  }
  return sum_wall_faces(id, KOKKOS_LAMBDA(int x, int y, int z, int) {
    const Real d = step * D + (nut.data() != nullptr ? share * nut(x, y, z) : Real(0));
    return detail::fv_wall_flux<Real>(table(id), s, c(x, y, z), d, step);
  });
}

template <class S, class Exec, class Real>
double KokkosSolver<S, Exec, Real>::fv_wall_held(CellId id) const {
  const FView anti = fv_anti_;
  const CView down = fv_c1_, up = fv_c2_;
  const int n[3] = {cfg_.nx, cfg_.ny, cfg_.nz};
  return sum_wall_faces(id, KOKKOS_LAMBDA(int x, int y, int z, int i) {
    const int c[3] = {SS::cx(i), SS::cy(i), SS::cz(i)};
    const int a = c[0] != 0 ? 0 : (c[1] != 0 ? 1 : 2);
    const Real d = down(x, y, z), u = up(x, y, z);
    if (c[a] > 0) return -fv_held(Real(anti(x, y, z, a)), Real(1), Real(1), d, u);  // the lower face
    int p[3] = {x, y, z};
    p[a] = fv_wrap(p[a] + 1, n[a]);
    return fv_held(Real(anti(p[0], p[1], p[2], a)), d, u, Real(1), Real(1));
  });
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::find_area_flux() {
  bool any = false;
  for (int id = 1; id < next_id_; ++id) any = any || table_host_(id).by_area;
  area_flux_ = {};
  if (!any) return;
  const FlagView flags = flags_;
  const TableView table = table_;
  const LinkIdx rows = link_row_;
  const LinkQ q = link_q_;
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz, n = int(scalars_.size());
  const auto cells = list_cells<Exec, IndexList>(
      "lattiflow::area_flux_cells", cells_, KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        if (is_boundary(flags(x, y, z)) || rows(x, y, z) < 0) return false;
        const Upstream<SS> up(x, y, z, nx, ny, nz);
        for (int i = 1; i < SS::Q; ++i) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          const CellId id = flags(xs, ys, zs);
          if (is_boundary(id) && table(id).by_area) return true;
        }
        return false;
      });
  const Kokkos::View<Real***, Kokkos::LayoutRight, DeviceT> more("lattiflow::area_flux", cells.extent(0), n, SS::Q);
  Kokkos::parallel_for(
      "lattiflow::area_flux", FvRange(0, index_t(cells.extent(0))), KOKKOS_LAMBDA(const index_t j) {
        int x, y, z;
        cell_coords<Layout>(cells(j), nx, ny, nz, x, y, z);
        const int row = rows(x, y, z);
        const Upstream<SS> up(x, y, z, nx, ny, nz);
        const Upstream<S> flow(x, y, z, nx, ny, nz);
        for (int i = 1; i < SS::Q; ++i) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          const CellId id = flags(xs, ys, zs);
          if (!is_boundary(id) || !table(id).by_area) continue;
          const double share = face_share<S>({-SS::cx(i), -SS::cy(i), -SS::cz(i)}, id,
                                             [&](int k) { return double(q(row, k)); },
                                             [&](int k) {
                                               int xk, yk, zk;
                                               flow(k, xk, yk, zk);
                                               return flags(xk, yk, zk);
                                             });
          for (int s = 0; s < n; ++s)
            if (table(id).scalar_type[s] == kScFlux)
              more(j, s, i) = Real((share - 1) * double(table(id).scalar_value[s]));
        }
      });
  area_flux_ = {cells, more};
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::add_area_flux(int s, const FView& h, const CView& q) const {
  const auto a = area_flux_;
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  const bool lattice = h.data() != nullptr;
  Kokkos::parallel_for(
      "lattiflow::add_area_flux", FvRange(0, index_t(a.cells.extent(0))), KOKKOS_LAMBDA(const index_t j) {
        int x, y, z;
        cell_coords<Layout>(a.cells(j), nx, ny, nz, x, y, z);
        for (int i = 1; i < SS::Q; ++i) {
          if (lattice)
            h(x, y, z, SS::opp(i)) += a.more(j, s, i);
          else
            q(x, y, z) += a.more(j, s, i);
        }
      });
}

template <class S, class Exec, class Real>
double KokkosSolver<S, Exec, Real>::area_flux_sum(CellId id, int s) const {
  if (!table_host_(id).by_area || table_host_(id).scalar_type[s] != kScFlux) return 0.0;
  const auto a = area_flux_;
  const FlagView flags = flags_;
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  double sum = 0;
  Kokkos::parallel_reduce(
      "lattiflow::area_flux_sum", FvRange(0, index_t(a.cells.extent(0))),
      KOKKOS_LAMBDA(const index_t j, double& acc) {
        int x, y, z;
        cell_coords<Layout>(a.cells(j), nx, ny, nz, x, y, z);
        const Upstream<SS> up(x, y, z, nx, ny, nz);
        for (int i = 1; i < SS::Q; ++i) {
          int xs, ys, zs;
          up(i, xs, ys, zs);
          if (flags(xs, ys, zs) == id) acc += double(a.more(j, s, i));
        }
      },
      sum);
  return sum;
}

template <class S, class Exec, class Real>
double KokkosSolver<S, Exec, Real>::scalar_flux(CellId id, int s) {
  if (s < 0 || s >= int(scalars_.size()))
    throw std::invalid_argument("lattiflow::scalar_flux: there is no scalar " + std::to_string(s));
  for (const IbmBody& b : ibm_)
    if (b.id == id) throw std::invalid_argument("lattiflow::scalar_flux: not available for an immersed body (IBM)");
  if (!is_boundary(id) || id >= next_id_)
    throw std::invalid_argument("lattiflow::scalar_flux: id " + std::to_string(int(id)) +
                                " is not a registered boundary");
  no_phase("scalar_flux");
  const BcEntry<Real>& e = table_host_(id);
  require_wall_at_rest(e.type, e.ux != Real(0) || e.uy != Real(0) || e.uz != Real(0) || e.profile, id);
  find_area_flux();
  const ScalarField& sc = scalars_[s];
  for (const FluxRecord::Entry& r : fluxes_.entries)
    if (r.id == id && r.s == s) {
      if (r.end == time_step_) return r.mean();
      find_flat_ice();
      const double next = area_flux_sum(id, s) + flat_ice_flux(id, s, true) +
             (sc.fv ? fv_wall_flux(id, s, sc.fine.data() ? sc.fine : sc.c, 1.0, fv_eddy_share(s)) : lattice_wall_flux(id, s, sc.h));
      return !sc.fv && fluxes_.ran == time_step_ ? 0.5 * (last_flux(id, s) + next) : next;  // two steps: FluxRecord
    }
  fluxes_.entries.push_back({id, s, sc.fv});
  return scalar_flux(id, s);
}

}  // namespace lattiflow::detail
