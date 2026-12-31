// KokkosSolver: scalars of the finite-volume schemes.
// The functions are declared, with comments, in solver_impl.hpp.
#pragma once

#include "lattiflow/detail/uniform/solver_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::no_populations(int s, const char* what) const {
  if (field(s, what).fv)
    throw std::invalid_argument(std::string("lattiflow::") + what + ": scalar " +
                                std::to_string(s) + " uses " + fv_name(field(s, what).scheme) +
                                " and has no populations (its value is scalar(s))");
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::fv_field(int s, const char* what) const -> const ScalarField& {
  const ScalarField& sc = field(s, what);
  if (!sc.fv)
    throw std::invalid_argument(std::string("lattiflow::") + what + ": scalar " +
                                std::to_string(s) +
                                " uses ScalarScheme::Lattice (its state is populations(s))");
  return sc;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::no_fv_scalars(const char* what, const char* feature) const {
  if (any_fv())
    throw std::logic_error(std::string("lattiflow::") + what +
                           ": finite-volume scalars (ScalarScheme::Weno5, Muscl, ...) do not support " +
                           feature + " yet");
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::fv_check_diffusivity(double d, const char* what) {
  if (4.0 * S::dim * d > 1.0)
    throw std::invalid_argument(
        std::string("lattiflow::") + what + ": a finite-volume scalar needs diffusivity <= " +
        "1 / (4 dim) = " + std::to_string(0.25 / S::dim) + " (got " + std::to_string(d) +
        "); use ScalarScheme::Lattice for a diffusive scalar");
}

template <class S, class Exec, class Real>
std::string KokkosSolver<S, Exec, Real>::fv_unsupported() {
  if (phase_on_) return "a phase field";
  if (!ibm_.empty()) return "immersed bodies (IBM)";
  if (pm_.active()) return "moving porous shapes";
  if (adj_.active() || sadj_.active() || shape_.active())
    return "the adjoint (set_brinkman, shape markers)";
  for (CellId id : ids_host_)
    if (id >= kFirstPorousId) return "porous zones (add_porous)";
  return "";
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::advance_fv(int steps) {
  const std::string no = fv_unsupported();
  if (!no.empty())
    throw std::logic_error("lattiflow::run: finite-volume scalars (ScalarScheme::Weno5, Muscl, ...) do "
                           "not support " + no + " yet");
  for (const ScalarField& sc : scalars_)
    if (sc.fv && sc.relax) fv_check_sponge<S::dim>(sc.scheme, sponge_max_, sc.diffusivity);
  fv_parts_ = 1;
  // not known before the first window of the run, which has one step for a scalar with bounds
  if (steps > 0 && fv_nut_.data() != nullptr) fv_eddy_ = std::numeric_limits<double>::infinity();
  while (steps > 0) {
    const int m = std::min(steps, fv_start(fv_fixed_ > 0));
    for (int s = 0; s < int(scalars_.size()); ++s)
      if (scalars_[s].fv) fv_midpoint(s, m);
    fv_react(m);
    start_fluxes(m);
    fluxes_.start(true, m, flow_step_ + m);
    fluxes_.on[1] = fluxes_.on[1] && steps == m;  // the last window
    fluxes_.add(true, -1, [&](const FluxRecord::Entry& e) { return m * area_flux_sum(e.id, e.s); });
    if (fv_nut_.data() != nullptr) Kokkos::deep_copy(fv_nut_, Real(0));
    if (has_boundaries_) find_near();
    if (!flat_ice_.empty()) flat_ice_start();
    for (int k = 0; k < m; ++k) {
      flux_sum_ = k == 0 ? FluxSum::Start : FluxSum::Add;
      advance_flow(1);
      fv_add_links(k == 0);
    }
    fluxes_.add(true, -1, [&](const FluxRecord::Entry& e) { return flat_ice_flux(e.id, e.s, false); });
    fv_exchange();
    if (fv_nut_.data() != nullptr) fv_eddy_ = fv_largest_eddy() / m;
    if (ice_.on) ice_capacity(), ice_corners(false);
    bool limited = false;
    for (const ScalarField& sc : scalars_) limited |= fv_limited(sc.scheme) || sc.bounded();
    const double out = limited ? fv_outflow() : 0.0;
    if (fine_.r > 1) fine_.cfl = fine_.r == 2 ? fine_split<2>() : fine_split<4>();
    for (int s = 0; s < int(scalars_.size()); ++s)
      if (scalars_[s].fine.data()) fine_update(s, m);
      else if (scalars_[s].fv) fv_update(s, m, out);
    if (ice_.on) ice_corners(true);
    fv_m_prev_ = m;
    steps -= m;
  }
}

template <class S, class Exec, class Real>
int KokkosSolver<S, Exec, Real>::fv_start(bool fixed, bool margin) {
  // diffusion: D m 4 dim <= 1 (fv_check_diffusivity); a double, 1 / D can be too large for an int
  double most = fixed ? fv_fixed_ : kFvMaxWindow;
  const auto largest = [&](const ScalarField& sc) {
    const bool one_part = !fixed && (margin || sc.bounded()) && sc.prandtl > 0.0;
    return sc.diffusivity + (one_part ? 2.0 * fv_eddy_ / sc.prandtl : 0.0);
  };
  for (const ScalarField& sc : scalars_)
    if (sc.fv) most = std::min(most, 0.25 / (S::dim * largest(sc)));
  if (sponge_max_ > 0.0) most = std::min(most, 0.25 / sponge_max_);
  if (const double speed = reaction_speed(); speed > 0.0) most = std::min(most, kFvReaction / speed);
  most = std::max(1.0, std::floor(most));
  if (fixed) {
    if (most < fv_fixed_)
      throw std::logic_error("lattiflow::run: the fixed window of " + std::to_string(fv_fixed_) +
                             " steps (set_fv_window) is too long for the diffusivity of a "
                             "finite-volume scalar, for the sponge layer or for a reaction: at most " +
                             std::to_string(int(most)) + " steps (1 / (4 dim D), 1 / (4 rate), 0.1 / its speed)");
    with_output_forcing([&](const auto& F) {
      compute_moments<S, Exec>(f_, flags_, table_, F, fv_rho_, VectorView(), state_viscosity_,
                                bc_u_);
    });
    return fv_fixed_;
  }
  double cell = 0.0, mx[3] = {0.0, 0.0, 0.0};
  with_output_forcing([&](const auto& F) {
    density_and_flux<S, Exec>(f_, flags_, table_, F, fv_rho_, state_viscosity_, bc_u_, cell, mx);
  });
  const double flux = margin ? mx[0] + mx[1] + mx[2] : cell;
  int m = int(most);
  if (flux > 0.0) m = int(std::clamp(std::floor(kFvCfl / flux), 1.0, most));
  for (const ScalarField& sc : scalars_)
    if (sc.fv && (sc.scheme != ScalarScheme::Weno5 || sc.bounded())) {
      const double loss = fv_loss<S::dim>(flux, largest(sc), sc.relax ? sponge_max_ : 0.0);
      while (m > 1 && m * loss > 1.0) --m;
    }
  return m;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::fv_midpoint(int s, int m) {
  const ScalarField& sc = scalars_[s];
  const double per_step = sc.have_prev ? 1.0 / fv_m_prev_ : 0.0;
  fv_ahead(s, sc.c_mid, 0.5 * m * per_step);
  if (sc.c_force.data() != nullptr)
    fv_ahead(s, sc.c_force, (0.5 * (m + 1) - (force_reads_flow() ? 1.0 : 0.0)) * per_step);
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::fv_react(int m) {
  const int n = int(scalars_.size()), nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  Kokkos::Array<CView, kMaxScalars> cs, old, q, out;  // out: empty without a reaction
  bool any = false, known = true;
  for (int s = 0; s < n; ++s) {
    const ScalarField& sc = scalars_[s];
    cs[s] = sc.c;
    old[s] = sc.fv ? sc.c_prev : sc.c;
    q[s] = sc.q;
    if (sc.fv) out[s] = sc.q_react;
    any = any || out[s].data() != nullptr;
    known = known && (!sc.fv || sc.have_prev);
  }
  if (!any) return;
  const Reactions<Real> react = reactions();
  const FlagView flags = flags_;
  const Real per_step = known ? Real(1.0 / fv_m_prev_) : Real(0), steps = Real(m);
  Kokkos::parallel_for(
      "lattiflow::fv_react", FvRange(0, cells_), KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        if (is_boundary(flags(x, y, z))) return;
        Real c[kMaxScalars], c0[kMaxScalars], r[kMaxScalars];
        for (int s = 0; s < n; ++s) c[s] = cs[s](x, y, z), c0[s] = old[s](x, y, z);
        const auto rate = [&](int s, const Real* v) {
          return react.on(s) ? react.rate(s, x, y, z, [&](int k) { return v[k]; }) : Real(0);
        };
        window_rates(n, rate, c, c0, per_step, steps, r);
        for (int s = 0; s < n; ++s)
          if (out[s].data() != nullptr)
            out[s](x, y, z) = r[s] + (q[s].data() != nullptr ? q[s](x, y, z) : Real(0));
      });
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::fv_ahead(int s, const CView& mid, double r) {
  const CView c = scalars_[s].c, prev = scalars_[s].c_prev;
  Kokkos::parallel_for(
      "lattiflow::fv_midpoint", fv_cells(), KOKKOS_LAMBDA(int x, int y, int z) {
        mid(x, y, z) = r == 0.0 ? c(x, y, z)
                                : Real(c(x, y, z) + r * (double(c(x, y, z)) - prev(x, y, z)));
      });
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::find_near() {
  if (near_known_) return;
  if (!inner_ids_.data())
    inner_ids_ = FlagView("lattiflow::inner_ids", cfg_.nx, cfg_.ny, cfg_.nz);
  const FlagView flags = flags_, inner = inner_ids_;
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  near_cells_ = list_cells<Exec, IndexList>(
      "lattiflow::near_cells", cells_, KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        const auto id = [&](const int(&o)[3]) {
          return flags(wrap(x + o[0], nx), wrap(y + o[1], ny), wrap(z + o[2], nz));
        };
        const bool near = fv_near_boundary<S>(id) || near_porous<S>(id);
        inner(x, y, z) = near ? CellId(1) : flags(x, y, z);
        return near;
      });
  near_known_ = true;
}

template <class S, class Exec, class Real>
template <bool Near>
void KokkosSolver<S, Exec, Real>::fv_add_links(bool first) {
  const FView f = f_next_, js = fv_js_;
  const FlagView flags = flags_;
  const TableView table = table_;
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  const Real nu3 = Real(3.0 * viscosity());
  const FlagView inner = inner_ids_;
  const auto list = near_cells_;
  const bool skip = !Near && has_boundaries_;
  Kokkos::parallel_for(
      Near ? "lattiflow::fv_links_near" : "lattiflow::fv_links",
      FvRange(0, Near ? index_t(list.extent(0)) : cells_), KOKKOS_LAMBDA(const index_t k) {
        int x, y, z;
        cell_coords<Layout>(Near ? list(k) : k, nx, ny, nz, x, y, z);
        if (skip && is_boundary(inner(x, y, z))) return;
        const auto id = [&](const int(&o)[3]) {
          return flags(wrap(x + o[0], nx), wrap(y + o[1], ny), wrap(z + o[2], nz));
        };
        const auto pop = [&](const int(&o)[3], int i) {
          return f(wrap(x + o[0], nx), wrap(y + o[1], ny), wrap(z + o[2], nz), i);
        };
        for (int a = 0; a < S::dim; ++a) {
          const Real J = link_flux<S, Real, Near>(a, id, pop, table, nu3, Real(1));
          js(x, y, z, a) = first ? J : js(x, y, z, a) + J;
        }
      });
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::fv_exchange() {
  const FView f = f_, js = fv_js_;
  const DensityView r0 = fv_rho_, r1 = fv_rho1_;
  const CView ex = fv_ex_;
  const FlagView flags = flags_;
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  const bool walls = has_boundaries_;
  Kokkos::parallel_for(
      "lattiflow::fv_exchange", FvRange(0, cells_), KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        double r = r0(x, y, z);
        for (int a = 0; a < S::dim; ++a)
          r -= double(js(a == 0 ? wrap(x + 1, nx) : x, a == 1 ? wrap(y + 1, ny) : y,
                         a == 2 ? wrap(z + 1, nz) : z, a)) -
               double(js(x, y, z, a));
        double out = 0;
        if (walls && !is_boundary(flags(x, y, z)) &&
            fv_near_boundary<S>([&](const int(&o)[3]) {
              return flags(wrap(x + o[0], nx), wrap(y + o[1], ny), wrap(z + o[2], nz));
            })) {
          double now = 0;
          for (int i = 0; i < S::Q; ++i) now += double(f(x, y, z, i));
          out = r - now;
          r = now;
        }
        ex(x, y, z) = Real(out);
        r1(x, y, z) = r;
      });
}

template <class S, class Exec, class Real>
double KokkosSolver<S, Exec, Real>::fv_outflow() const {
  const FView js = fv_js_;
  const DensityView r0 = fv_rho_, r1 = fv_rho1_;
  const CView ex = fv_ex_;
  const FlagView flags = flags_;
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  double most = 0;
  Kokkos::parallel_reduce(
      "lattiflow::fv_outflow", FvRange(0, cells_),
      KOKKOS_LAMBDA(const index_t idx, double& acc) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        if (is_boundary(flags(x, y, z))) return;
        double out = Kokkos::fmax(double(ex(x, y, z)), 0.0);
        for (int a = 0; a < S::dim; ++a)
          out += Kokkos::fmax(double(js(a == 0 ? wrap(x + 1, nx) : x, a == 1 ? wrap(y + 1, ny) : y,
                                        a == 2 ? wrap(z + 1, nz) : z, a)), 0.0) -
                 Kokkos::fmin(double(js(x, y, z, a)), 0.0);
        acc = Kokkos::fmax(acc, out / Kokkos::fmin(double(r0(x, y, z)), double(r1(x, y, z))));
      },
      Kokkos::Max<double>(most));
  return most;
}

template <class S, class Exec, class Real>
double KokkosSolver<S, Exec, Real>::fv_largest_eddy() const {
  const CView nut = fv_nut_;
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  double most = 0;
  Kokkos::parallel_reduce(
      "lattiflow::fv_largest_eddy", FvRange(0, cells_),
      KOKKOS_LAMBDA(const index_t idx, double& acc) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        acc = Kokkos::fmax(acc, double(nut(x, y, z)));
      },
      Kokkos::Max<double>(most));
  return most;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::find_rule_cells() {
  if (fv_rules_known_) return;
  if (!fv_marks_.data())
    fv_marks_ = FlagView("lattiflow::fv_marks", cfg_.nx, cfg_.ny, cfg_.nz);
  fv_rule_list_ = fv_rule_cells<S, Exec, IndexList>(flags_, fv_marks_);
  fv_rules_known_ = true;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::fv_update(int s, int m, double out) {
  const ScalarField& sc = scalars_[s];
  const bool keeps = fv_limited(sc.scheme) || sc.bounded(), eddies = sc.prandtl > 0.0;
  const double D = sc.diffusivity + (eddies ? fv_eddy_ / sc.prandtl : 0.0);  // the largest
  const int n = keeps || eddies
                    ? fv_parts<S::dim>(keeps ? out : 0.0, D, sc.relax ? sponge_max_ : 0.0, m) : 1;
  fv_parts_ = std::max(fv_parts_, n);
  const auto update = [&](const auto& eddy) {
    if (sc.bounded() && n > 1)  // the flow sped up too much for one upwind step (scalar_bounds.hpp)
      fv_update(MusclFaces{ScalarScheme::Muscl}, eddy, s, m, n);
    else if (sc.scheme == ScalarScheme::Weno5)
      fv_update(WenoFaces{}, eddy, s, m, n);
    else
      fv_update(MusclFaces{sc.scheme}, eddy, s, m, n);
  };
  if (eddies)
    update(FvEddy<Real, CView>{fv_nut_});
  else
    update(FvNoEddy{});
}

template <class S, class Exec, class Real>
template <class Faces, class Eddy>
void KokkosSolver<S, Exec, Real>::fv_update(const Faces& faces, const Eddy& eddy, int s, int m, int n) {  // n: parts of the window
  ScalarField& sc = scalars_[s];
  ScalarStage<Faces, Real, CView, FView, DensityView, FlagView, TableView, FView, Eddy> st;
  st.faces = faces;
  st.eddy = eddy;
  if constexpr (Eddy::on) st.eddy.share = Real(1.0 / (n * sc.prandtl));
  st.js = fv_js_;
  st.r0 = fv_rho_;
  st.r1 = fv_rho1_;
  st.ex = fv_ex_;
  st.flags = flags_;
  st.table = table_;
  st.q = sc.reaction.op.empty() ? sc.q : sc.q_react;
  if (area_flux_.cells.extent(0) > 0 || flat_ice_gives(s)) {
    if (!sc.q_wall.data()) sc.q_wall = CView("lattiflow::fv_wall_source", cfg_.nx, cfg_.ny, cfg_.nz);
    if (st.q.data()) Kokkos::deep_copy(sc.q_wall, st.q);
    else Kokkos::deep_copy(sc.q_wall, Real(0));
    add_area_flux(s, FView(), sc.q_wall);
    flat_ice_salt(s, sc.q_wall, m);
    st.q = sc.q_wall;
  }
  st.bc_u = bc_u_;
  if (sc.relax) st.sig = sponge_sig_;
  st.tf = sc.target_field;
  st.target = Real(sc.target);
  st.n[0] = cfg_.nx;
  st.n[1] = cfg_.ny;
  st.n[2] = cfg_.nz;
  st.dim = S::dim;
  st.s = s;
  st.dt = Real(double(m) / n);
  st.D = Real(sc.diffusivity);
  st.rate = Real(sc.rate);
  for (int k = 0; k < 3; ++k) st.g[k] = Real(sc.g[k]);
  st.part.size = 1.0 / n;
  const bool bounded = sc.bounded() && !fv_limited(faces.scheme);
  if (bounded) st.anti = fv_anti_;
  const bool brief = fv_short_form<Exec>(st);  // weno_inner.hpp
  if (brief && has_boundaries_) find_rule_cells();
  const int stages = fv_stages(faces.scheme);
  CView from = sc.c;  // the values at the start of the window stay there: the next c_prev
  for (int i = 0; i < n; ++i) {
    const CView to = (n - i) % 2 == 1 ? sc.c_prev : fv_c1_;  // the last part ends in c_prev
    st.part.from = double(i) / n;
    st.c0 = from;
    for (int k = 0; k < stages; ++k) {  // the last but one into c2, the others into `to`
      st.c = k == 0 ? from : st.out;
      st.out = k == stages - 2 ? fv_c2_ : to;
      st.rk = fv_rk<Real>(k, stages);
      st.weight = Real(fv_weight(k, stages));
      fluxes_.add(true, s, [&](const FluxRecord::Entry& e) {
        return fv_weight(k, stages) *
               fv_wall_flux(e.id, s, st.c, double(m) / n, sc.prandtl > 0.0 ? 1.0 / (n * sc.prandtl) : 0.0);
      });
      if (brief)
        run_short_form<S::dim, Exec>(Faces::label, st, has_boundaries_ ? fv_marks_ : FlagView(),
                                     has_boundaries_ ? fv_rule_list_ : IndexList());
      else
        Kokkos::parallel_for(Faces::label, fv_cells(), st);
    }
    from = to;
  }
  for (int step = 0; bounded && step < 2; ++step)  // from: the new values, c_prev; the stages are free
    Kokkos::parallel_for("lattiflow::fv_bounds", fv_cells(),
                         FvBounds<Real, CView, FView, decltype(fv_rho1_), FlagView>{
                             from, fv_anti_, fv_rho1_, flags_, fv_c1_, fv_c2_, sc.lo, sc.hi,
                             {cfg_.nx, cfg_.ny, cfg_.nz}, S::dim, step == 1});
  if (bounded) fluxes_.add(true, s, [&](const FluxRecord::Entry& e) { return fv_wall_held(e.id); });
  std::swap(sc.c, sc.c_prev);
  sc.have_prev = true;
}

template <class S, class Exec, class Real>
double KokkosSolver<S, Exec, Real>::fv_total(const CView& c) const {
  const FView f = f_;
  const FlagView flags = flags_;
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  double total = 0;
  Kokkos::parallel_reduce(
      "lattiflow::fv_total", FvRange(0, cells_),
      KOKKOS_LAMBDA(const index_t idx, double& acc) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        if (is_boundary(flags(x, y, z))) return;
        double r = 0;
        for (int i = 0; i < S::Q; ++i) r += double(f(x, y, z, i));
        acc += r * double(c(x, y, z));
      },
      total);
  return total;
}

}  // namespace lattiflow::detail
