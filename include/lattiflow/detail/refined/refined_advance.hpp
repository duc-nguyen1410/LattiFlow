// The kernels of RefinedKokkosSolver's time step: fill_halos(), stream_collide(),
// store_moments() and those of the finite-volume scalars.
// Defined here and not in the class: compiling these kernels is by far the slowest part of
// the build. Only the units generated from src/refined_advance.cpp.in include this file,
// each for a part of the kernels (CMakeLists.txt), so they compile in parallel.
#pragma once

#include "lattiflow/detail/refined/refined_impl.hpp"
#include "lattiflow/detail/cell/link_flux.hpp"
#include "lattiflow/detail/refined/refined_phase_follow.hpp"
#include "lattiflow/detail/refined/refined_rows.hpp"
#include "lattiflow/detail/refined/refined_weno_advance.hpp"
#include "lattiflow/detail/refined/refined_weno_bounds.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real, int B>
template <class Model, class Src>
void RefinedKokkosSolver<S, Exec, Real, B>::fill_halos(int L, Real w, const Model& model, const Src& src) {
  Level& l = levels_[L];
  const bool coarser = L > 0, finer = L + 1 < num_levels();
  using Fill = HaloFill<S, B, Real, FView, MView, HaloView, CellList, Model, Src>;
  if (l.halo.extent(0) > 0) {
    Fill fill;
    fill.src = src;
    fill.entries = l.halo;
    fill.dst = l.cur;
    if (coarser) {
      fill.coarse_old = levels_[L - 1].mom_old;
      fill.coarse_new = levels_[L - 1].mom_new;
      fill.stencil = levels_[L - 1].stencil;
    }
    fill.own = l.mom_new;
    if (finer) fill.fine = levels_[L + 1].mom_new;
    fill.w = w;
    fill.omega = l.omega;
    fill.scale_c = Real(coarser ? tau(L) / (2.0 * tau(L - 1)) : 1.0);
    fill.scale_f = Real(finer ? 2.0 * tau(L) / tau(L + 1) : 1.0);
    if constexpr (Fill::kGeneral) {  // TRT / MRT / LES
      fill.model = model;
      fill.lam_c = coarser ? odd_lambda(L - 1) : Real(0);
      fill.lam_f = finer ? odd_lambda(L + 1) : Real(0);
      fill.tau_l = Real(tau(L));
      fill.tau_lc = Real(coarser ? tau(L - 1) : 1.0);
      fill.tau_lf = Real(finer ? tau(L + 1) : 1.0);
    }
    fill.lev = Real(std::ldexp(1.0, -L));
    fill.lev_c = Real(std::ldexp(1.0, -(L - 1)));
    fill.lev_f = Real(std::ldexp(1.0, -(L + 1)));
    fill.buoy = buoyancy();
    fill.nsc = int(l.sc.size());
    for (int s = 0; s < fill.nsc; ++s) {
      fill.hdst[s] = l.sc[s].h;
      fill.omega_s[s] = Real(1.0 / tau_s(s, L));
      fill.ref_s[s] = Real(scalars_[s].reference);
      fill.scale_sc[s] = Real(coarser ? tau_s(s, L) / (2.0 * tau_s(s, L - 1)) : 1.0);
      fill.scale_sf[s] = Real(finer ? 2.0 * tau_s(s, L) / tau_s(s, L + 1) : 1.0);
    }
    if (ice_.on) {
      const IceLaw<double> law = ice_law<double>();
      fill.ice.s = ice_.law.temperature;
      fill.ice.id = ice_.id;
      fill.ice.part = Real(law.part);
      fill.ice.melting = Real(law.tm);
      fill.ice.flags = l.flags;
      for (int frozen = 0; frozen < 2; ++frozen) {
        const auto t = [&](int k) { return std::ldexp(law.odd(frozen ? 0.0 : 1.0, SS::cs2), k) + 0.5; };
        fill.ice.kn[0][frozen] = Real((1.0 - 1.0 / t(L)) * t(L) / (2.0 * t(L - 1)));
        fill.ice.kn[1][frozen] = Real((1.0 - 1.0 / t(L)) * 2.0 * t(L) / t(L + 1));
        fill.ice.to_coarse = Real(2.0 * t(L - 1) / t(L));  // of the last: ice
      }
    }
    if constexpr (kOnCpu<Exec> && !kIsEddy<Model> && !kIsViscosity<Model>) {
      const int parts = Exec().concurrency();
      Kokkos::parallel_for("lattiflow::halo_fill", Kokkos::RangePolicy<Exec>(0, parts),
                           FillCells<S, Real, Fill>{fill, parts, force_field_on()});
      return;
    }
    const Kokkos::RangePolicy<Exec> cells(0, l.halo.extent(0));
    if constexpr (!std::is_same_v<Src, NoBlockSources>) {
      if (force_field_on()) {
        Kokkos::parallel_for("lattiflow::halo_fill", cells, HaloFillForce<Real, Fill>{fill});
        return;
      }
    }
    Kokkos::parallel_for("lattiflow::halo_fill", cells, fill);
  }
}

template <class S, class Exec, class Real, int B>
template <bool General, bool Scalars, class Model, class Src>
void RefinedKokkosSolver<S, Exec, Real, B>::stream_collide(int L, const Model& model, const Src& src) {
  Level& l = levels_[L];
  const Real scale = Real(std::ldexp(1.0, -L));  // force in level lattice units
  using SC = std::conditional_t<kIsEddy<Model>, EddyScalars<ScalarsT, FView>, ScalarsT>;
  SC sc;
  static_cast<ScalarsT&>(sc) = scalars_for(L, true);
  if constexpr (kIsEddy<Model>)
    if (any_fv()) sc.sum = fv_.levels[L].nut;
  const auto make = [&](auto general, auto, const auto& ids, const auto& own_ids) {
    using Ids = std::decay_t<decltype(ids)>;
    using OwnIds = std::decay_t<decltype(own_ids)>;
    constexpr bool kGeneral = decltype(general)::value;  // of this kernel
    BlockStreamCollide<S, Real, FView, Ids, TableView, NbrView, SC, B, kGeneral, Scalars,
                       Model, Src, OwnIds>
        kernel{l.cur, l.old, ids, table_, l.nbr, sc, l.omega,
               Real(force_[0]) * scale, Real(force_[1]) * scale, Real(force_[2]) * scale, scale,
               model};
    kernel.ib = ibm_.field(L);
    kernel.bc_u = l.bc_u;
    kernel.src = src;
    kernel.links = l.links;
    kernel.own_ids = own_ids;
    kernel.jump = l.jump;
    return kernel;
  };
  constexpr bool kMayBePlain = !Scalars && std::is_same_v<Src, NoBlockSources>;
  if constexpr (kByRows<Model> && !Src::kReact) {
    if (num_levels() > 1) {  // with the records, into what becomes mom_new
      const auto store = moments_kernel(L, l.cur, scalars_for(L, true), l.mom_old, -1, src);
      const RowRecords<std::decay_t<decltype(store)>, IndexList, CellList> records{
          store, l.row_first, l.row_records};
      step_rows<Exec, General, kMayBePlain>("lattiflow::block_stream_collide", l.nblocks, make,
                                            l.flags, l.inner_ids, has_boundaries_, any_force(),
                                            records);
      return;
    }
  }
  step_cells<Exec, General, kMayBePlain>("lattiflow::block_stream_collide",
                                         Shape::interior * index_t(l.nblocks), make, l.flags,
                                         l.inner_ids, l.near_cells, has_boundaries_, any_force());
}

template <class S, class Exec, class Real, int B>
template <class Model, class Src>
void RefinedKokkosSolver<S, Exec, Real, B>::start_shear(int L, const Model& model, const Src& src) {
  const Level& l = levels_[L];
  const Real scale = Real(std::ldexp(1.0, -L));
  using Step = BlockStreamCollide<S, Real, FView, FlagView, TableView, NbrView, ScalarsT, B, true, true, Model, Src,
                                  FlagView>;
  Step step{l.cur, l.old, l.flags, table_, l.nbr, scalars_for(L, true), l.omega, Real(force_[0]) * scale,
            Real(force_[1]) * scale, Real(force_[2]) * scale, scale, model};
  step.ib = ibm_.field(L);
  step.src = src;
  step.own_ids = l.flags;
  Kokkos::parallel_for("lattiflow::start_shear", Policy(0, index_t(Shape::interior) * l.nblocks),
                       StartShear<S, Real, B, Step, CView>{step, l.shear});
}

template <class S, class Exec, class Real, int B>
template <class Src>
auto RefinedKokkosSolver<S, Exec, Real, B>::moments_kernel(int L, const FView& g, const ScalarsT& sc,
                                                           const MView& out, int only,
                                                           const Src& src) const {
  const Level& l = levels_[L];
  StoreMoments<S, Real, FView, FlagView, TableView, MView, CellList, NbrView, ScalarsT, B, Src> st{
      g, l.flags, table_, l.mom_cells, out, l.nbr, sc};
  st.omega = l.omega;
  st.lev = Real(std::ldexp(1.0, -L));
  st.bc_u = l.bc_u;
  st.only = only;
  st.src = src;
  st.second = Real(first_order() ? 0 : 1);
  st.links = l.links;
  st.jump = l.jump;
  return st;
}

template <class S, class Exec, class Real, int B>
template <class Src>
void RefinedKokkosSolver<S, Exec, Real, B>::store_moments(int L, const FView& g, const ScalarsT& sc, const MView& out, int only,
                   const Src& src) {
  const auto st = moments_kernel(L, g, sc, out, only, src);
  const char* name = only < 0 ? "lattiflow::store_moments" : "lattiflow::store_scalar_moments";
  const Kokkos::RangePolicy<Exec> cells(0, st.cells.extent(0));
  if constexpr (!std::is_same_v<Src, NoBlockSources>) {
    if (force_field_on()) {
      Kokkos::parallel_for(name, cells, StoreMomentsForce<Real, std::decay_t<decltype(st)>>{st});
      return;
    }
  }
  Kokkos::parallel_for(name, cells, st);
}

// ---- finite-volume scalars (declared with comments in refined_impl.hpp) -------------
template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::fv_copy(int L, int s, bool to_fv) {
  const CView c = levels_[L].sc[s].c;
  const FView v = fv_.levels[L].sc[s].now;
  const FlagView f = levels_[L].flags;
  const TableView t = table_;
  Kokkos::parallel_for(
      "lattiflow::fv_copy", Policy(0, Shape::interior * levels_[L].nblocks),
      KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / Shape::interior;
        int x, y, z;
        Shape::coords(idx - b * Shape::interior, x, y, z);
        const int p = Shape::index(x, y, z), q = Weno::Shape::index(x, y, z);
        if (is_boundary(f(p, b))) c(p, b) = t(f(p, b)).scalar_value[s];
        if (to_fv)
          v(q, 0, b) = c(p, b);
        else if (!is_boundary(f(p, b)))
          c(p, b) = v(q, 0, b);
      });
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::fv_ahead(int L, double steps) {
  auto& v = fv_.levels[L];
  const FlagView flags = levels_[L].flags;
  for (int s = 0; s < int(scalars_.size()); ++s) {
    if (!scalars_[s].fv || !force_reads(s)) continue;
    const FView now = v.sc[s].now, old = v.sc[s].old;
    const CView c = levels_[L].sc[s].c;
    const double r = v.sc[s].have_last ? steps * std::ldexp(1.0, -L) / (v.t_now - v.t_old) : 0.0;
    Kokkos::parallel_for(
        "lattiflow::fv_ahead", Policy(0, Shape::cells * levels_[L].nblocks),
        KOKKOS_LAMBDA(const index_t idx) {
          const int b = idx / Shape::cells, p = idx - b * Shape::cells;
          if (is_boundary(flags(p, b))) return;
          int x, y, z;
          Shape::place(p, x, y, z);
          const int q = Weno::Shape::index(x, y, z);
          const double value = now(q, 0, b);
          c(p, b) = Real(r != 0.0 ? value + r * (value - double(old(q, 0, b))) : value);
        });
  }
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::fv_react(int L) {
  Level& l = levels_[L];
  const auto& v = fv_.levels[L];
  const int n = int(scalars_.size());
  Kokkos::Array<FView, kMaxScalars> now, old;  // empty: a lattice scalar, which no reaction here reads
  Kokkos::Array<CView, kMaxScalars> q, out;    // out: empty without a reaction
  bool any = false, known = true;
  for (int s = 0; s < n; ++s) {
    if (!scalars_[s].fv) continue;
    now[s] = v.sc.at(s).now;
    old[s] = v.sc.at(s).old;
    known = known && v.sc.at(s).have_last;
    q[s] = l.sc[s].q;
    if (scalars_[s].reaction.op.empty()) continue;
    any = true;
    if (int(l.sc[s].q_react.extent(1)) != l.nblocks)
      l.sc[s].q_react = CView("lattiflow::refined_fv_reaction", Shape::cells, l.nblocks);
    out[s] = l.sc[s].q_react;
  }
  if (!any) return;
  const ReactionsT react{pack_reactions<Real>(scalars_), places(L)};
  const FlagView flags = l.flags;
  const Real per_step = known ? Real(std::ldexp(1.0, -L) / (v.t_now - v.t_old)) : Real(0), steps = Real(v.m);
  Kokkos::parallel_for(
      "lattiflow::refined_fv_react", Policy(0, Shape::interior * l.nblocks), KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / Shape::interior;
        int x, y, z;
        Shape::coords(idx - b * Shape::interior, x, y, z);
        const int p = Shape::index(x, y, z), k = Weno::Shape::index(x, y, z);
        if (is_boundary(flags(p, b))) return;
        Real c[kMaxScalars], c0[kMaxScalars], r[kMaxScalars];
        for (int s = 0; s < n; ++s) {
          const bool fv = now[s].data() != nullptr;
          c[s] = fv ? now[s](k, 0, b) : Real(0);
          c0[s] = fv ? old[s](k, 0, b) : Real(0);
        }
        const auto rate = [&](int s, const Real* w) { return react.rate(s, p, b, [&](int j) { return w[j]; }); };
        window_rates(n, rate, c, c0, per_step, steps, r);
        for (int s = 0; s < n; ++s)
          if (out[s].data() != nullptr) out[s](p, b) = r[s] + (q[s].data() != nullptr ? q[s](p, b) : Real(0));
      });
}

template <class S, class Exec, class Real, int B>
std::vector<double> RefinedKokkosSolver<S, Exec, Real, B>::reaction_speeds() const {
  if (std::all_of(scalars_.begin(), scalars_.end(), [](const ScalarInfo& s) { return s.reaction.op.empty(); }))
    return {};
  const int n = int(scalars_.size()), nlev = num_levels();
  std::vector<Kokkos::Array<CView, kMaxScalars>> c(nlev);   // lattice scalars
  std::vector<Kokkos::Array<FView, kMaxScalars>> v(nlev);   // finite-volume scalars
  Kokkos::Array<double, kMaxScalars> h{};  // a hundredth of the largest value
  for (int L = 0; L < nlev; ++L)
    for (int s = 0; s < n; ++s) {
      if (scalars_[s].fv)
        v[L][s] = fv_.levels[L].sc.at(s).now;
      else
        c[L][s] = levels_[L].sc[s].c;
      const CView cs = c[L][s];
      const FView vs = v[L][s];
      const FlagView flags = levels_[L].flags;
      double most = 0.0;
      Kokkos::parallel_reduce(
          "lattiflow::refined_largest_value", Policy(0, Shape::interior * levels_[L].nblocks),
          KOKKOS_LAMBDA(const index_t idx, double& m) {
            const int b = idx / Shape::interior;
            int x, y, z;
            Shape::coords(idx - b * Shape::interior, x, y, z);
            const int p = Shape::index(x, y, z);
            if (is_boundary(flags(p, b))) return;
            m = Kokkos::fmax(m, Kokkos::fabs(vs.data() != nullptr ? double(vs(Weno::Shape::index(x, y, z), 0, b))
                                                                  : double(cs(p, b))));
          },
          Kokkos::Max<double>(most));
      h[s] = std::max(h[s], 0.01 * most);
    }
  for (int s = 0; s < n; ++s)
    if (!(h[s] > 0.0)) h[s] = 0.01;
  std::vector<double> out(nlev, 0.0);
  for (int L = 0; L < nlev; ++L) {
    const BlockReactions<double, CView, BlockPlaces<D, B, Real, WhereView>> react{pack_reactions<double>(scalars_),
                                                                                  places(L)};
    const Kokkos::Array<CView, kMaxScalars> cs = c[L];
    const Kokkos::Array<FView, kMaxScalars> vs = v[L];
    const FlagView flags = levels_[L].flags;
    Kokkos::parallel_reduce(
        "lattiflow::refined_reaction_speed", Policy(0, Shape::interior * levels_[L].nblocks),
        KOKKOS_LAMBDA(const index_t idx, double& m) {
          const int b = idx / Shape::interior;
          int x, y, z;
          Shape::coords(idx - b * Shape::interior, x, y, z);
          const int p = Shape::index(x, y, z), k = Weno::Shape::index(x, y, z);
          if (is_boundary(flags(p, b))) return;
          double w[kMaxScalars];
          for (int s = 0; s < n; ++s) w[s] = vs[s].data() != nullptr ? double(vs[s](k, 0, b)) : double(cs[s](p, b));
          const auto rate = [&](int s, const double* a) { return react.rate(s, p, b, [&](int j) { return a[j]; }); };
          m = Kokkos::fmax(m, reaction_speed_at(n, rate, w, h.data()));
        },
        Kokkos::Max<double>(out[L]));
  }
  return out;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::fv_force(int L, const typename Level::ForceField& out, const typename Level::ForceField& given,
              const FvBuoyancy& m, double ahead) {
  const Level& l = levels_[L];
  const FlagView flags = l.flags;
  const double scale = std::ldexp(1.0, -L);
  const Kokkos::Array<CView, 3> f{out.f[0], out.f[1], out.f[2]}, g{given.f[0], given.f[1], given.f[2]};
  bool first = true;
  for (int s = 0; s < int(scalars_.size()); ++s) {
    if (!scalars_[s].fv || !(m.b[s][0] != 0.0 || m.b[s][1] != 0.0 || m.b[s][2] != 0.0)) continue;
    const FView now = fv_.levels[L].sc[s].now, old = fv_.levels[L].sc[s].old;
    const double r = fv_.levels[L].sc[s].have_last ? ahead : 0.0;
    const double b0 = m.b[s][0], b1 = m.b[s][1], b2 = m.b[s][2], ref = m.ref[s];
    const bool start = first;
    first = false;
    Kokkos::parallel_for(
        "lattiflow::fv_force", Policy(0, Shape::cells * l.nblocks),
        KOKKOS_LAMBDA(const index_t idx) {
          const int b = idx / Shape::cells, p = idx - b * Shape::cells;
          int x, y, z;
          Shape::place(p, x, y, z);
          const int q = Weno::Shape::index(x, y, z);
          double c = 0.0;
          if (!is_boundary(flags(p, b))) {
            c = double(now(q, 0, b));
            if (r != 0.0) c += r * (c - double(old(q, 0, b)));
            c = scale * (c - ref);
          }
          const double bs[3] = {b0, b1, b2};
          for (int a = 0; a < D; ++a) {
            const double before =
                start ? (g[a].data() != nullptr ? double(g[a](p, b)) : 0.0) : double(f[a](p, b));
            f[a](p, b) = Real(before + bs[a] * c);
          }
        });
  }
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::fv_links(int L) {
  const Level& l = levels_[L];
  const auto& v = fv_.levels[L];
  const FView g = l.old, g1 = l.cur, js = v.js;
  const FlagView flags = l.flags;
  const TableView table = table_;
  const NbrView nbr = l.nbr;
  const typename Weno::MeanView r0 = v.r0, r1 = v.r1;
  const CView ex = v.ex;
  const auto walls = v.walls;
  const bool first = v.done == 0, last = v.done + 1 == v.m;
  const Real nu3 = Real(tau(L) - 0.5), lev = Real(std::ldexp(1.0, -L));
  constexpr int side = B + 1, faces = D == 2 ? side * side : side * side * side;
  // lower faces of the cells 0 .. B: also the upper faces of the block
  if constexpr (kOnCpu<Exec>) {
    using Row = LinkFluxRow<S, Real, B, FView, FlagView, TableView, NbrView, typename Weno::MeanView,
                            std::decay_t<decltype(walls)>>;
    Kokkos::parallel_for("lattiflow::fv_links", Policy(0, index_t(Row::kRows) * l.nblocks),
                         Row{g, js, flags, l.inner_ids, table, nbr, r0, walls, first, nu3, lev});
  } else
  Kokkos::parallel_for(
      "lattiflow::fv_links", Policy(0, index_t(faces) * l.nblocks),
      KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / faces, i = idx - index_t(b) * faces;
        const int x = i % side, y = (i / side) % side, z = D == 3 ? i / (side * side) : 0;
        const auto id = [&](const int(&o)[3]) {
          return flags(Shape::index(x + o[0], y + o[1], z + o[2]), b);
        };
        // f*_i as the flow reads it: a block of this level in place, else the halo cell
        const auto pop = [&](const int(&o)[3], int k) {
          const int c[3] = {x + o[0], y + o[1], z + o[2]};
          const int d[3] = {c[0] < 0 ? -1 : c[0] >= B, c[1] < 0 ? -1 : c[1] >= B,
                            D == 3 ? (c[2] < 0 ? -1 : c[2] >= B) : 0};
          if (d[0] != 0 || d[1] != 0 || d[2] != 0) {
            const int nb = nbr((d[0] + 1) + 3 * (d[1] + 1) + 9 * (d[2] + 1), b);
            if (nb >= 0) return g(Shape::index(c[0] - d[0] * B, c[1] - d[1] * B, c[2] - d[2] * B), k, nb);
          }
          return g(Shape::index(c[0], c[1], c[2]), k, b);
        };
        const int p = Shape::index(x, y, z);
        for (int a = 0; a < D; ++a) {
          if ((a != 0 && x == B) || (a != 1 && y == B) || (a != 2 && z == B)) continue;
          const Real J = walls(b) ? link_flux<S, Real, true>(a, id, pop, table, nu3, lev)
                                  : link_flux<S, Real, false>(a, id, pop, table, nu3, lev);
          js(p, a, b) = first ? J : js(p, a, b) + J;
        }
        if (first && x < B && y < B && z < B) {
          double r = 0;
          for (int k = 0; k < S::Q; ++k) r += double(g(p, k, b));
          r0(p, b) = r;
        }
      });
  if (!last) return;
  // as fv_exchange() of the regular solver
  Kokkos::parallel_for(
      "lattiflow::fv_exchange", Policy(0, Shape::interior * l.nblocks),
      KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / Shape::interior;
        int x, y, z;
        Shape::coords(idx - b * Shape::interior, x, y, z);
        const int p = Shape::index(x, y, z);
        double r = r0(p, b), out = 0;
        for (int a = 0; a < D; ++a)
          r -= double(js(Shape::index(x + (a == 0), y + (a == 1), z + (a == 2)), a, b)) -
               double(js(p, a, b));
        if (walls(b) && !is_boundary(flags(p, b)) && fv_near_boundary<S>([&](const int(&o)[3]) {
              return flags(Shape::index(x + o[0], y + o[1], z + o[2]), b);
            })) {
          double now = 0;
          for (int i = 0; i < S::Q; ++i) now += double(g1(p, i, b));
          out = r - now;
          r = now;
        }
        ex(p, b) = Real(out);
        r1(p, b) = r;
      });
}

template <class S, class Exec, class Real, int B>
double RefinedKokkosSolver<S, Exec, Real, B>::fv_largest_flux(int L) const {
  const FView g = levels_[L].cur;
  const FlagView flags = levels_[L].flags;
  double most = 0;
  Kokkos::parallel_reduce(
      "lattiflow::fv_largest_flux", Policy(0, Shape::interior * levels_[L].nblocks),
      KOKKOS_LAMBDA(const index_t idx, double& acc) {
        const int b = idx / Shape::interior;
        int x, y, z;
        Shape::coords(idx - b * Shape::interior, x, y, z);
        const int p = Shape::index(x, y, z);
        if (is_boundary(flags(p, b))) return;
        double j[3] = {0, 0, 0};
        for (int i = 0; i < S::Q; ++i) {
          const double f = g(p, i, b);
          j[0] += S::cx(i) * f;
          j[1] += S::cy(i) * f;
          j[2] += S::cz(i) * f;
        }
        acc = Kokkos::fmax(acc, Kokkos::fabs(j[0]) + Kokkos::fabs(j[1]) + Kokkos::fabs(j[2]));
      },
      Kokkos::Max<double>(most));
  return most;
}

}  // namespace lattiflow::detail
