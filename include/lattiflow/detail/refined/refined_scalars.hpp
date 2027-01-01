// RefinedKokkosSolver: scalars of the lattice scheme.
// The functions are declared, with comments, in refined_impl.hpp.
#pragma once

#include "lattiflow/detail/refined/refined_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real, int B>
int RefinedKokkosSolver<S, Exec, Real, B>::add_scalar(double diffusivity, ScalarScheme scheme,
    double turbulent_prandtl, int finer) {
  check_turbulent_prandtl(turbulent_prandtl, cfg_.smagorinsky);
  if (!(diffusivity > 0.0))
    throw std::invalid_argument("lattiflow::add_scalar: diffusivity must be > 0");
  if (int(scalars_.size()) >= kMaxScalars)
    throw std::runtime_error("lattiflow::add_scalar: at most " + std::to_string(kMaxScalars) +
                             " scalars are supported");
  if (finer != 1 && finer != 2 && finer != 4)
    throw std::invalid_argument("lattiflow::add_scalar: finer must be 1, 2 or 4");
  if (finer > 1 && (scheme != ScalarScheme::Weno5 || turbulent_prandtl > 0.0))
    throw std::invalid_argument("lattiflow::add_scalar: finer needs the scheme weno5 without turbulent_prandtl");
  if (finer > 1 && finer_.r > 1 && finer_.r != finer)
    throw std::invalid_argument("lattiflow::add_scalar: all scalars on finer cells need the same finer, here " +
                                std::to_string(finer_.r));
  const bool fv = scheme != ScalarScheme::Lattice;
  if (fv && reactions_on())
    throw std::logic_error("lattiflow::add_scalar: finite-volume scalars cannot be added next to a "
                           "reaction (set_reaction) yet");
  if (fv) fv_check_diffusivity(diffusivity, "add_scalar");
  scalars_.push_back({diffusivity});
  const int s = int(scalars_.size()) - 1;
  scalars_[s].fv = fv;
  scalars_[s].scheme = scheme;
  scalars_[s].prandtl = turbulent_prandtl;
  scalars_[s].finer = finer;
  if (finer > 1 && finer_.r == 1) {
    finer_.r = finer;
    split_weights(D, finer, finer_.along, finer_.inverse);
  }
  if (!levels_.empty()) {
    alloc_scalar(s);
    set_scalar_uniform(0.0, s);
  }
  return s;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_scalar_bounds(int s, double lower, double upper) {
  if (!info(s, "set_scalar_bounds").fv)
    throw std::invalid_argument("lattiflow::set_scalar_bounds: scalar " + std::to_string(s) +
                                " needs a finite-volume scheme (ScalarScheme::Weno5, Muscl, ...)");
  if (scalars_[s].finer > 1)
    throw std::invalid_argument("lattiflow::set_scalar_bounds: not for a scalar on finer cells (finer of add_scalar)");
  fv_check_bounds(lower, upper);
  scalars_[s].lo = lower;
  scalars_[s].hi = upper;
  if (!levels_.empty()) fv_.set_bounds(s, lower, upper);
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_scalar_uniform(double value, int s) {
  info(s, "set_scalar_uniform");
  require_built("set_scalar_uniform");
  forget_fluxes();
  with_reactions(s, [&] {
    for (int L = 0; L < num_levels(); ++L) fill_scalar(L, s, CView(), value);
  });
  if (time_step_ == 0) init_moments();  // the records of the flow hold half of the buoyancy
  if (scalars_[s].fv) set_fv_values(s);
  if (!scalars_[s].fv || is_ice_salt(s)) init_scalar_moments(s);
  if (force_reads(s) || force_reads_flow()) {
    force_known_ = false;
    start_again();
  }
}

template <class S, class Exec, class Real, int B>
std::vector<std::vector<double>> RefinedKokkosSolver<S, Exec, Real, B>::padded_values(const ScalarFn& fn,
    const std::array<double, 3>& shift) const {
  std::vector<std::vector<double>> vals(num_levels());
  for (int L = 0; L < num_levels(); ++L) {
    const Level& l = levels_[L];
    const auto n = grid(L);
    const double h = std::ldexp(1.0, -L);
    const std::size_t total = std::size_t(Shape::cells) * l.nblocks;
    std::vector<double> x(total), y(total), z(total, 0.0);
    for (int b = 0; b < l.nblocks; ++b)
      for (int p = 0; p < Shape::cells; ++p) {
        int c[3];
        Shape::place(p, c[0], c[1], c[2]);
        double* out[3] = {&x[std::size_t(b) * Shape::cells + p],
                          &y[std::size_t(b) * Shape::cells + p],
                          &z[std::size_t(b) * Shape::cells + p]};
        for (int d = 0; d < D; ++d) {
          const int g = (l.coords[b][d] * kB + c[d] + n[d]) % n[d];
          *out[d] = (g + 0.5 + shift[d]) * h;
        }
      }
    vals[L].resize(total);
    fn(total, x.data(), y.data(), z.data(), vals[L].data());
  }
  return vals;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_scalar(const ScalarFn& fn, int s) {
  info(s, "set_scalar");
  require_built("set_scalar");
  if (!fn) throw std::invalid_argument("lattiflow::set_scalar: empty function");
  forget_fluxes();
  std::vector<std::vector<double>> vals, fine;
  if (scalars_[s].finer > 1) fine = finer_values(fn, vals);
  else vals = padded_values(fn);
  with_reactions(s, [&] {
  for (int L = 0; L < num_levels(); ++L) {
    const Level& l = levels_[L];
    Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::HostSpace,
                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>
        hv(vals[L].data(), Shape::cells, l.nblocks);
    CView dv("lattiflow::scalar_init", Shape::cells, l.nblocks);
    auto mirror = Kokkos::create_mirror_view(dv);
    for (int b = 0; b < l.nblocks; ++b)
      for (int p = 0; p < Shape::cells; ++p) mirror(p, b) = Real(hv(p, b));
    Kokkos::deep_copy(dv, mirror);
    fill_scalar(L, s, dv, 0.0);
  }
  });
  if (time_step_ == 0) init_moments();  // the records of the flow hold half of the buoyancy
  if (scalars_[s].fv) set_fv_values(s);
  if (!fine.empty()) finer_set(s, fine);
  if (!scalars_[s].fv || is_ice_salt(s)) init_scalar_moments(s);
  if (force_reads(s) || force_reads_flow()) {
    force_known_ = false;
    start_again();
  }
}

template <class S, class Exec, class Real, int B>
double RefinedKokkosSolver<S, Exec, Real, B>::total_scalar(int s) const {
  info(s, "total_scalar");
  require_built("total_scalar");
  double total = 0;
  for (int L = 0; L < num_levels(); ++L) {
    const Level& l = levels_[L];
    const FView h = l.sc[s].h;
    const FlagView f = l.flags;
    const bool stored = kept(s);  // sum_i h_i = C + Q/2 there: the value kept per cell
    const bool fv = scalars_[s].fv;  // sum rho C, what its update keeps
    const bool heat = is_ice(s);     // of water and ice
    const bool salt = is_ice_salt(s);  // of water and ice
    const CView water = salt ? ice_.phi[L] : CView(), held = salt ? ice_.salt[L] : CView();
    const CellId ice = ice_.id;
    const FView g = l.cur;
    const CView c = l.sc[s].c;
    double m = 0;
    Kokkos::parallel_reduce(
        "lattiflow::refined_total_scalar", Policy(0, Shape::interior * l.nblocks),
        KOKKOS_LAMBDA(const index_t idx, double& acc) {
          const int b = idx / Shape::interior;
          int x, y, z;
          Shape::coords(idx - b * Shape::interior, x, y, z);
          const int p = Shape::index(x, y, z);
          if (salt && f(p, b) == ice) acc += double(held(p, b));
          if (is_boundary(f(p, b)) && !(heat && f(p, b) == ice)) return;
          if (fv) {
            double r = 0;
            for (int i = 0; i < S::Q; ++i) r += double(g(p, i, b));
            if (salt) r += double(water(p, b)) - 1.0;
            acc += r * double(c(p, b));
            return;
          }
          if (stored && !heat) {
            acc += double(c(p, b));
            return;
          }
          for (int i = 0; i < SS::Q; ++i) acc += double(h(p, i, b));
        },
        m);
    total += std::ldexp(m, -D * L);
  }
  return total;
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::scalars_for(int L, bool current,
    bool output) const -> ScalarsT {
  ScalarsT t;
  const Level& l = levels_[L];
  t.n = int(l.sc.size());
  t.buoy = output ? state_force_ : buoyancy();
  t.n_buoyant = t.buoy.n;
  const Real scale = Real(std::ldexp(1.0, -L));
  for (int a = 0; a < 3; ++a) {
    t.buoy.f0[a] *= scale;
    for (int s = 0; s < kMaxScalars; ++s) t.buoy.b[s][a] *= scale;
  }
  for (int s = 0; s < t.n; ++s) {
    if (!is_ice(s)) t.h_in[s] = current ? l.sc[s].h : l.sc[s].h_old;  // the heat has a step of its own
    t.h_out[s] = l.sc[s].h_old;
    t.c[s] = l.sc[s].c;
    t.omega[s] = Real(1.0 / tau_s(s, L));
    t.ref[s] = Real(scalars_[s].reference);
  }
  return t;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::alloc_scalar(int s) {
  if (scalars_[s].fv) {
    alloc_fv(s);
    return;
  }
  for (auto& l : levels_) {
    if (int(l.sc.size()) > s) continue;
    const auto alloc = [&](const char* label) {
      return FView(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)),
                   Shape::cells, SS::Q, l.nblocks);
    };
    l.sc.push_back({alloc("lattiflow::refined_h"), alloc("lattiflow::refined_h_old"),
                    CView("lattiflow::refined_c", Shape::cells, l.nblocks)});
  }
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::init_scalar_moments(int s) {
  if (is_ice(s) || is_ice_salt(s)) {  // the heat, and with a new salinity the salt in the ice
    for (int L = 0; L < num_levels(); ++L) {
      fill_heat(L, is_ice_salt(s));
      ice_records(L, levels_[L].mom_new);
      ice_records(L, levels_[L].mom_old);
    }
    return;
  }
  for (int L = 0; L < num_levels(); ++L) {
    Level& l = levels_[L];
    if (l.mom_cells.extent(0) == 0) continue;
    porous_jump(L, l.old, scalars_for(L, false));
    const MView both[2] = {l.mom_new, l.mom_old};  // a plain array: nvcc rejects a braced list here
    for (const MView& out : both) {
      with_sources(L, [&](const auto& src) { store_moments(L, l.old, scalars_for(L, false), out, s, src); });
    }
  }
  Kokkos::fence();
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::store_scalar_values(int L) {
  const Level& l = levels_[L];
  const FlagView f = l.flags;
  const TableView t = table_;
  for (int s = 0; s < int(l.sc.size()); ++s) {
    if (scalars_[s].fv || is_ice(s)) continue;  // c is the value
    const FView h = l.sc[s].h;
    const CView c = l.sc[s].c;
    const bool kept = source_on(s), fresh = time_step_ == 0;
    Kokkos::parallel_for(
        "lattiflow::refined_scalar_values", Policy(0, Shape::cells * l.nblocks),
        KOKKOS_LAMBDA(const index_t idx) {
          const int b = idx / Shape::cells, p = idx - b * Shape::cells;
          const CellId id = f(p, b);
          if (is_boundary(id)) {
            c(p, b) = t(id).scalar_value[s];
            return;
          }
          int x, y, z;
          Shape::place(p, x, y, z);
          const auto in = [](int k) { return k >= 0 && k < kB; };
          const bool interior = in(x) && in(y) && in(z);
          if (kept && (fresh || interior)) return;
          double v = 0;
          for (int i = 0; i < SS::Q; ++i) v += double(h(p, i, b));
          c(p, b) = Real(v);
        });
  }
  Kokkos::fence();
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::fill_scalar(int L, int s, const CView& vals,
    double uniform, bool again) {
  const Level& l = levels_[L];
  const FView g = l.cur, h = l.sc[s].h, h2 = l.sc[s].h_old, none;
  const CView c = l.sc[s].c;
  const FlagView f = l.flags;
  const TableView t = table_;
  const bool per_cell = vals.data() != nullptr;
  if (scalars_[s].fv) {
    if (per_cell)
      Kokkos::deep_copy(c, vals);
    else
      Kokkos::deep_copy(c, Real(uniform));
    return;
  }
  ScalarsT sc = scalars_for(L, true, true);  // the force of the stored populations
  const SrcT src = sources(L);
  SrcT out = sources(L, true);
  if (time_step_ == 0 && !again) {  // as with_start_forcing() of the uniform grid
    if (sc.buoy.n > 0) {
      sc.buoy = {}, sc.n_buoyant = 0;
      for (int a = 0; a < 3; ++a) sc.buoy.f0[a] = Real(std::ldexp(force_[a], -L));
    }
    if (any_fv())  // the force per cell without the buoyancy of finite-volume scalars
      for (int a = 0; a < 3; ++a) out.sponge.ff[a] = {l.given_state.f[a]};
  }
  const Real fx = sc.buoy.f0[0], fy = sc.buoy.f0[1], fz = sc.buoy.f0[2];
  const double nu = state_viscosity(L), lv = std::ldexp(1.0, -L), ref = scalars_[s].reference;
  const auto ib = ibm_.field(L);
  Kokkos::parallel_for(
      "lattiflow::refined_fill_scalar", Policy(0, Shape::cells * l.nblocks),
      KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / Shape::cells, p = idx - b * Shape::cells;
        double r[3], v[3];  // read before c is written: it is part of a buoyancy force
        block_cell_values<S, SS>(g, none, f, t, sc, fx, fy, fz, nu, lv, 0, p, b, r);
        block_cell_values<S, SS>(g, none, f, t, sc, fx, fy, fz, nu, lv, 1, p, b, v, ib, out);
        const double ru[3] = {r[0] * v[0], r[0] * v[1], r[0] * v[2]};
        double cv = per_cell ? double(vals(p, b)) : uniform, half = 0;
        c(p, b) = Real(cv);
        if (src.scalar.on[s])  // a source term: the populations get C + Q/2 (scalar.hpp fill_scalar)
          half = 0.5 * double(src.scalar.source(s, p, b, 0, Real(ru[0]), Real(ru[1]), Real(ru[2]),
                                                Real(cv)));
        for (int i = 0; i < SS::Q; ++i) {
          const double cu = SS::cx(i) * ru[0] + SS::cy(i) * ru[1] + SS::cz(i) * ru[2];
          const double after = cv + half, before = cv - half;
          h(p, i, b) = Real(SS::w(i) * (after + (after - ref) * cu / SS::cs2));
          h2(p, i, b) = Real(SS::w(i) * (before + (before - ref) * cu / SS::cs2));  // before the collision (init_scalar_moments())
        }
      });
  Kokkos::fence();
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::scalar_from_populations(int L, int s) {
  const Level& l = levels_[L];
  const FView g = l.cur, h = l.sc[s].h, none;
  const CView c = l.sc[s].c;
  const FlagView f = l.flags;
  const TableView t = table_;
  const ScalarsT sc = scalars_for(L, true, true);  // the force of the stored populations
  const SrcT src = sources(L), out = sources(L, true);
  const Real fx = sc.buoy.f0[0], fy = sc.buoy.f0[1], fz = sc.buoy.f0[2];
  const double nu = state_viscosity(L), lv = std::ldexp(1.0, -L);
  const auto ib = ibm_.field(L);
  Kokkos::parallel_for(
      "lattiflow::refined_scalar_from_populations", Policy(0, Shape::cells * l.nblocks),
      KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / Shape::cells, p = idx - b * Shape::cells;
        Real m = 0;
        for (int i = 0; i < SS::Q; ++i) m += h(p, i, b);
        if (src.scalar.on[s] && !is_boundary(f(p, b))) {
          double r[3], v[3];
          block_cell_values<S, SS>(g, none, f, t, sc, fx, fy, fz, nu, lv, 0, p, b, r);
          block_cell_values<S, SS>(g, none, f, t, sc, fx, fy, fz, nu, lv, 1, p, b, v, ib, out);
          m = src.scalar.value_post(s, p, b, 0, Real(r[0] * v[0]), Real(r[0] * v[1]),
                                    Real(r[0] * v[2]), m);
        }
        c(p, b) = m;
      });
  Kokkos::fence();
}

}  // namespace lattiflow::detail
