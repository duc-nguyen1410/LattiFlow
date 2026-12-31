// RefinedKokkosSolver: what the walls give to the scalars (cell/wall_flux.hpp), as uniform/solver_wall_flux.hpp.
// The sums of a level are in its cell volumes: one is 2^(-dim L) of level 0, and level L makes 2^L steps in one
// of level 0. Those of the finite-volume scalars: RefinedWeno::wall_flux().
// The functions are declared, with comments, in refined_impl.hpp.
#pragma once

#include "lattiflow/detail/refined/refined_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real, int B>
double RefinedKokkosSolver<S, Exec, Real, B>::lattice_wall_flux(int L, CellId id, int s, const FView& h) const {
  const FlagView flags = levels_[L].flags;
  const TableView table = table_;
  const CellId ice = ice_.on ? ice_.id : kFluid;
  const Real part = is_ice(s) ? Real(ice_law<double>().part) : Real(1);
  double sum = 0;
  Kokkos::parallel_reduce(
      "lattiflow::refined_wall_flux", Policy(0, Shape::interior * levels_[L].nblocks),
      KOKKOS_LAMBDA(const index_t idx, double& acc) {
        const int b = idx / Shape::interior;
        int x, y, z;
        Shape::coords(idx - b * Shape::interior, x, y, z);
        const int p = Shape::index(x, y, z);
        if (is_boundary(flags(p, b)) && flags(p, b) != ice) return;
        const auto own = [&](int k) { return Real(h(p, k, b)); };
        for (int i = 1; i < SS::Q; ++i)
          if (flags(p + Shape::up(SS::cx(i), SS::cy(i), SS::cz(i)), b) == id)
            acc += double(scalar_boundary<SS, Real>(i, s, table(id), own, part)) - double(own(SS::opp(i)));
      },
      sum);
  return sum;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::find_area_flux() {
  bool any = false;
  for (int id = 1; id < next_id_; ++id) any = any || table_host_(id).by_area;
  const int n = int(scalars_.size());
  for (Level& l : levels_) {
    l.area_flux = {};
    if (!any || l.links.row.data() == nullptr) continue;
    const FlagView flags = l.flags;
    const TableView table = table_;
    const auto links = l.links;
    const auto cells = list_cells<Exec, IndexList>(
        "lattiflow::refined_area_flux_cells", Shape::interior * index_t(l.nblocks), KOKKOS_LAMBDA(const index_t idx) {
          const int b = idx / Shape::interior;
          int x, y, z;
          Shape::coords(idx - b * Shape::interior, x, y, z);
          const int p = Shape::index(x, y, z);
          if (is_boundary(flags(p, b)) || links.at(p, b) < 0) return false;
          for (int i = 1; i < SS::Q; ++i) {
            const CellId id = flags(p + Shape::up(SS::cx(i), SS::cy(i), SS::cz(i)), b);
            if (is_boundary(id) && table(id).by_area) return true;
          }
          return false;
        });
    const Kokkos::View<Real***, Kokkos::LayoutRight, DeviceT> more("lattiflow::refined_area_flux", cells.extent(0), n,
                                                                   SS::Q);
    Kokkos::parallel_for(
        "lattiflow::refined_area_flux", Policy(0, index_t(cells.extent(0))), KOKKOS_LAMBDA(const index_t j) {
          const int b = cells(j) / Shape::interior;
          int x, y, z;
          Shape::coords(cells(j) - b * Shape::interior, x, y, z);
          const int p = Shape::index(x, y, z), row = links.at(p, b);
          for (int i = 1; i < SS::Q; ++i) {
            const CellId id = flags(p + Shape::up(SS::cx(i), SS::cy(i), SS::cz(i)), b);
            if (!is_boundary(id) || !table(id).by_area) continue;
            const double share = face_share<S>(
                {-SS::cx(i), -SS::cy(i), -SS::cz(i)}, id, [&](int k) { return links.frac(row, k); },
                [&](int k) { return flags(p + Shape::up(S::cx(k), S::cy(k), S::cz(k)), b); });
            for (int s = 0; s < n; ++s)
              if (table(id).scalar_type[s] == kScFlux)
                more(j, s, i) = Real((share - 1) * double(table(id).scalar_value[s]));
          }
        });
    l.area_flux = {cells, more};
  }
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::add_area_flux(int L, int s, const FView& h, const CView& q) const {
  const auto a = levels_[L].area_flux;
  const bool lattice = h.data() != nullptr;
  Kokkos::parallel_for(
      "lattiflow::refined_add_area_flux", Policy(0, index_t(a.cells.extent(0))), KOKKOS_LAMBDA(const index_t j) {
        const int b = a.cells(j) / Shape::interior;
        int x, y, z;
        Shape::coords(a.cells(j) - b * Shape::interior, x, y, z);
        const int p = Shape::index(x, y, z);
        for (int i = 1; i < SS::Q; ++i) {
          if (lattice)
            h(p, SS::opp(i), b) += a.more(j, s, i);
          else
            q(p, b) += a.more(j, s, i);
        }
      });
}

template <class S, class Exec, class Real, int B>
double RefinedKokkosSolver<S, Exec, Real, B>::area_flux_sum(int L, CellId id, int s) const {
  if (!table_host_(id).by_area || table_host_(id).scalar_type[s] != kScFlux) return 0.0;
  const auto a = levels_[L].area_flux;
  const FlagView flags = levels_[L].flags;
  double sum = 0;
  Kokkos::parallel_reduce(
      "lattiflow::refined_area_flux_sum", Policy(0, index_t(a.cells.extent(0))),
      KOKKOS_LAMBDA(const index_t j, double& acc) {
        const int b = a.cells(j) / Shape::interior;
        int x, y, z;
        Shape::coords(a.cells(j) - b * Shape::interior, x, y, z);
        const int p = Shape::index(x, y, z);
        for (int i = 1; i < SS::Q; ++i)
          if (flags(p + Shape::up(SS::cx(i), SS::cy(i), SS::cz(i)), b) == id) acc += double(a.more(j, s, i));
      },
      sum);
  return sum;
}

template <class S, class Exec, class Real, int B>
double RefinedKokkosSolver<S, Exec, Real, B>::scalar_flux(CellId id, int s) {
  require_built("scalar_flux");
  no_two_fluids("scalar_flux");
  info(s, "scalar_flux");
  if (ibm_.has(id))
    throw std::invalid_argument("lattiflow::scalar_flux: not available for an immersed body (IBM)");
  if (!is_boundary(id) || id >= next_id_)
    throw std::invalid_argument("lattiflow::scalar_flux: id " + std::to_string(int(id)) +
                                " is not a registered boundary");
  const BcEntry<Real>& e = table_host_(id);
  require_wall_at_rest(e.type, e.ux != Real(0) || e.uy != Real(0) || e.uz != Real(0) || e.profile, id);
  find_area_flux();
  find_flat_ice();
  const bool fv = scalars_[s].fv;
  auto r = std::find_if(fluxes_.entries.begin(), fluxes_.entries.end(),
                        [&](const FluxRecord::Entry& k) { return k.id == id && k.s == s; });
  if (r == fluxes_.entries.end()) {
    fluxes_.entries.push_back({id, s, fv});
    r = std::prev(fluxes_.entries.end());
  }
  if (r->end == time_step_) return r->mean();
  const bool two = !fv && fluxes_.ran == time_step_;  // the last and the next step of every level: FluxRecord
  double sum = 0;
  for (int L = 0; L < num_levels(); ++L) {
    double now = area_flux_sum(L, id, s) + flat_ice_flux(L, id, s, true);
    if (fv && scalars_[s].finer > 1) {
      const auto& l = finer_.fv.levels[L];
      const int r = finer_.r;
      finer_walls();
      now += finer_.fv.volume * finer_.fv.wall_flux(L, id, s, l.sc.at(s).now, 1.0,
                                                    std::ldexp(scalars_[s].diffusivity, L) * r * r, 0.0, finer_.table);
    } else if (fv) {
      const auto& l = fv_.levels[L];
      now += fv_.wall_flux(L, id, s, l.sc.at(s).now, 1.0, std::ldexp(scalars_[s].diffusivity, L),
                           scalars_[s].prandtl > 0 ? 1.0 / (l.eddy_steps() * scalars_[s].prandtl) : 0.0, table_);
    } else {
      now += lattice_wall_flux(L, id, s, levels_[L].sc[s].h);
      if (two) now = mean_flux(L, id, s);
    }
    sum += std::ldexp(now, -(D - 1) * L);
  }
  return sum;
}

}  // namespace lattiflow::detail
