// RefinedKokkosSolver: scalars of the finite-volume schemes.
// The functions are declared, with comments, in refined_impl.hpp.
#pragma once

#include "lattiflow/detail/refined/refined_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::no_populations(int s, const char* what) const {
  if (info(s, what).fv)
    throw std::invalid_argument(std::string("lattiflow::") + what + ": scalar " +
                                std::to_string(s) + " uses " + fv_name(info(s, what).scheme) +
                                " and has no populations (its value is scalar(level, s))");
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::fv_check_diffusivity(double d, const char* what) const {
  const double most = std::ldexp(0.25 / D, -std::max(0, num_levels() - 1));
  if (d > most)
    throw std::invalid_argument(
        std::string("lattiflow::") + what + ": a finite-volume scalar needs diffusivity <= " +
        "1 / (4 dim 2^L) = " + std::to_string(most) + " with finest level L = " +
        std::to_string(std::max(0, num_levels() - 1)) + " (got " + std::to_string(d) +
        "); use ScalarScheme::Lattice for a diffusive scalar");
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::alloc_fv(int s) {
  fv_check_diffusivity(scalars_[s].diffusivity, "add_scalar");
  if (!any_fv()) {
    fv_tables();
    for (Level& l : levels_) l.given = l.force;
    for (Level& l : levels_) l.given_state = l.force_state;
  }
  if (scalars_[s].finer > 1 && finer_.fv.levels.empty()) finer_tables();
  fv_add(s);
  for (Level& l : levels_)
    l.sc.push_back({FView(), FView(), CView("lattiflow::refined_c", Shape::cells, l.nblocks)});
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::fv_tables() {
  std::vector<std::vector<std::array<int, 3>>> coords;
  std::vector<NbrView> nbr;
  std::vector<LeftOut> solid;
  std::vector<Kokkos::View<CellId**, Kokkos::LayoutLeft, Kokkos::HostSpace>> ids;
  for (const Level& l : levels_) {
    coords.push_back(l.coords);
    nbr.push_back(l.nbr);
    solid.push_back(l.solid);
    ids.push_back(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), l.flags));
  }
  fv_ = Weno{};
  fv_.build(nb_, coords, nbr, [&](int L, int b, int x, int y, int z) {
    return ids[L](Shape::index(x, y, z), b);
  }, solid);
  fv_geometry(ids);
  finer_tables();
  for (int s = 0; s < int(levels_[0].sc.size()); ++s)
    if (scalars_[s].fv) fv_add(s);
}

template <class S, class Exec, class Real, int B>
template <class Ids>
void RefinedKokkosSolver<S, Exec, Real, B>::fv_geometry(const std::vector<Ids>& ids) {
  fv_porous_ = false;
  for (int L = 0; L < num_levels(); ++L)
    for (int b = 0; b < levels_[L].nblocks; ++b)
      for (int p = 0; p < Shape::cells; ++p)
        if (ids[L](p, b) >= kFirstPorousId) fv_porous_ = true;
}

template <class S, class Exec, class Real, int B>
std::string RefinedKokkosSolver<S, Exec, Real, B>::fv_unsupported() const {
  if (ibm_.num_bodies() > 0) return "immersed bodies (IBM)";
  if (brinkman_) return "a Brinkman field (set_brinkman)";
  if (fv_porous_) return "porous zones (add_porous)";
  return "";
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_fv_values(int s) {
  for (int L = 0; L < num_levels(); ++L) fv_copy(L, s, true);
  if (scalars_[s].finer > 1) {
    finer_walls();
    finer_fill(s);
    finer_refresh(s);
  }
  fv_.new_values(s);
  fv_.refresh(s, scalars_[s].diffusivity, table_);
  update_fv_force(true);
  Kokkos::fence();
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::fv_buoyancy() const -> FvBuoyancy {
  FvBuoyancy m;
  for (int s = 0; s < int(scalars_.size()); ++s) {
    if (!scalars_[s].fv) continue;
    for (int a = 0; a < 3; ++a) {
      m.b[s][a] = -gravity_[a] * scalars_[s].expansion;
      if (m.b[s][a] != 0.0) {
        m.any = true;
        m.ref[s] = scalars_[s].reference;
      }
    }
  }
  return m;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::update_fv_force(bool values) {
  const FvBuoyancy now = fv_buoyancy();
  bool same = now == fv_force_b_;
  for (const Level& l : levels_)
    for (int a = 0; a < D; ++a) same = same && l.force_given.f[a].data() == l.given.f[a].data();
  if (same && !values) return;
  for (int L = 0; L < num_levels(); ++L) {
    Level& l = levels_[L];
    const bool aliased = l.force.f[0].data() == l.force_state.f[0].data();
    if (values && fv_state_b_.any) fv_force(L, l.force_state, l.given_state, fv_state_b_, 0.0);
    if (same && aliased) continue;
    l.force_given = l.given;
    if (now.any) {
      for (int a = 0; a < D; ++a)
        l.force.f[a] = CView("lattiflow::refined_fv_force", Shape::cells, l.nblocks);
      fv_force(L, l.force, l.given, now, 0.0);
    } else {
      l.force = l.given;
    }
  }
  fv_force_b_ = now;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::fv_windows(int left) {
  fv_.new_window();
  bool limited = false, all = true;
  for (const ScalarInfo& s : scalars_) {
    limited |= fv_limited(s.scheme) || s.bounded();
    all &= !s.fv || fv_limited(s.scheme);
  }
  const std::vector<double> speed = reaction_speeds();
  for (int L = 0; L < num_levels(); ++L) {
    const double flux = fv_largest_flux(L);
    double worst = 2.0 * flux;
    if (!speed.empty()) worst = std::max(worst, speed[L] / kFvReaction);
    for (const ScalarInfo& s : scalars_) {
      if (!s.fv) continue;
      const double d = std::ldexp(s.diffusivity, L) +
                       (s.prandtl > 0.0 ? 2.0 * fv_.levels[L].eddy / s.prandtl : 0.0);
      worst = std::max(worst, 4.0 * D * d);
      if (sponge_on() && s.relax) worst = std::max(worst, 4.0 * sponge_max_[L]);
      if (s.scheme != ScalarScheme::Weno5 || s.bounded())
        worst = std::max(worst, fv_loss<D>(flux, d, sponge_on() && s.relax ? sponge_max_[L] : 0.0));
    }
    fv_.levels[L].eddy = 0.0;
    const int most = L > 0 ? 2 * fv_.levels[L - 1].m : left;
    int& m = fv_.levels[L].m;
    m = all ? kFvMaxLevelWindow << L : kFvMaxLevelWindow;
    if (salty() && L + 1 == num_levels()) m = 1;  // the ice there exchanges salt with the water in every step
    while (m > 1 && (m > most || m * worst > 1.0)) m /= 2;
  }
  for (int L = num_levels() - 2; limited && L >= 0; --L)
    fv_.levels[L].m = std::min(fv_.levels[L].m, std::max(1, fv_.levels[L + 1].m / 2));
  finer_.fv.new_window();
  for (std::size_t L = 0; L < finer_.fv.levels.size(); ++L) finer_.fv.levels[L].m = fv_.levels[L].m;
}

template <class S, class Exec, class Real, int B>
bool RefinedKokkosSolver<S, Exec, Real, B>::fv_step(int L) {
  fv_links(L);
  if (++fv_.levels[L].done < fv_.levels[L].m) return false;
  fv_.levels[L].bc_u = levels_[L].bc_u;
  fv_.close_eddy(L);
  fv_.face_mass(L);
  if (finer_.r > 1) finer_window(L);
  const bool ice = salty() && L + 1 == num_levels();
  if (ice) ice_room(), ice_corners(false);
  bool limited = false;
  for (const ScalarInfo& sc : scalars_) limited |= fv_limited(sc.scheme) || sc.bounded();
  const double out = limited ? fv_.outflow(L) : 0.0;
  const double scale = std::ldexp(1.0, -L);
  for (int s = 0; s < int(scalars_.size()); ++s) {
    const ScalarInfo& sc = scalars_[s];
    if (!sc.fv) continue;
    typename Weno::Source src;
    src.q = sc.reaction.op.empty() ? levels_[L].sc[s].q : levels_[L].sc[s].q_react;
    if ((levels_[L].area_flux.cells.extent(0) > 0 || flat_ice_gives(s)) && sc.finer == 1) {
      CView& q = levels_[L].sc[s].q_wall;
      if (int(q.extent(1)) != levels_[L].nblocks)
        q = CView("lattiflow::refined_fv_wall_source", Shape::cells, levels_[L].nblocks);
      if (src.q.data()) Kokkos::deep_copy(q, src.q);
      else Kokkos::deep_copy(q, Real(0));
      add_area_flux(L, s, FView(), q);
      flat_ice_salt(L, s, q);
      src.q = q;
    }
    if (sponge_on() && sc.relax) {
      src.sig = levels_[L].sponge.sig;
      src.rate_max = sponge_max_[L];
    }
    src.tf = levels_[L].sc[s].tf;
    src.target = sc.target;
    src.rate = sc.rate * scale;
    for (int a = 0; a < 3; ++a) src.g[a] = sc.g[a] * scale;
    if (sc.finer > 1)
      finer_step(L, s, src);
    else
      fv_.step(L, s, std::ldexp(sc.diffusivity, L), src, out, table_);
  }
  fluxes_.add(true, -1, [&](const FluxRecord::Entry& e) { return std::ldexp(flat_ice_flux(L, e.id, e.s, false), -D * L); });
  if (ice) ice_corners(true), ice_exchange();
  fv_.moved(L);
  if (finer_.r > 1) finer_.fv.moved(L);
  return true;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::start_fv() {
  const std::string no = fv_unsupported();
  if (!no.empty())
    throw std::logic_error("lattiflow::run: finite-volume scalars (ScalarScheme::Weno5, Muscl, ...) "
                           "do not support " + no + " yet");
  const std::string not_finer = finer_unsupported();
  if (!not_finer.empty())
    throw std::logic_error("lattiflow::run: a scalar on finer cells (finer of add_scalar) " + not_finer);
  for (const ScalarInfo& s : scalars_)
    for (int L = 0; s.fv && s.relax && sponge_on() && L < num_levels(); ++L)
      fv_check_sponge<D>(s.scheme, sponge_max_[L], std::ldexp(s.diffusivity, L));
  for (auto& l : fv_.levels) l.eddy = std::numeric_limits<double>::infinity();
  update_fv_force(false);
  fv_.record = finer_.fv.record = &fluxes_;
  finer_walls();
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::find_near(Level& l) {
  l.inner_ids = FlagView("lattiflow::inner_ids", Shape::cells, l.nblocks);
  const FlagView flags = l.flags, inner = l.inner_ids;
  l.near_cells = list_cells<Exec, IndexList>(
      "lattiflow::near_cells", Shape::interior * index_t(l.nblocks),
      KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / Shape::interior;
        int x, y, z;
        Shape::coords(idx - b * Shape::interior, x, y, z);
        const auto id = [&](const int(&o)[3]) {
          return flags(Shape::index(x + o[0], y + o[1], z + o[2]), b);
        };
        const bool near = fv_near_boundary<S>(id) || near_porous<S>(id);
        inner(Shape::index(x, y, z), b) = near ? CellId(1) : flags(Shape::index(x, y, z), b);
        return near;
      });
}

}  // namespace lattiflow::detail
