// The kernels of RefinedKokkosSolver's time step: fill_halos(), stream_collide()
// and store_moments().
// Defined here and not in the class: compiling these kernels is by far the slowest part of
// the build. Only the units generated from src/refined_advance.cpp.in include this file,
// each for a part of the kernels (CMakeLists.txt), so they compile in parallel.
#pragma once

#include "lattiflow/detail/refined_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real, int B>
template <class Model, class Src>
void RefinedKokkosSolver<S, Exec, Real, B>::fill_halos(int L, Real w, const Model& model, const Src& src) {
  Level& l = levels_[L];
  const bool coarser = L > 0, finer = L + 1 < num_levels();
  using Fill = HaloFill<S, Real, FView, MView, HaloView, CellList, Model, Src>;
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
      fill.scale_sc[s] = Real(coarser ? tau_s(s, L) / (2.0 * tau_s(s, L - 1)) : 1.0);
      fill.scale_sf[s] = Real(finer ? 2.0 * tau_s(s, L) / tau_s(s, L + 1) : 1.0);
    }
    const Kokkos::RangePolicy<Exec> cells(0, l.halo.extent(0));
    if constexpr (std::is_same_v<Src, SrcT>) {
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
  BlockStreamCollide<S, Real, FView, FlagView, TableView, NbrView, ScalarsT, B, General, Scalars,
                     Model, Src>
      kernel{l.cur, l.old, l.flags, table_, l.nbr, scalars_for(L, true), l.omega,
             Real(force_[0]) * scale, Real(force_[1]) * scale, Real(force_[2]) * scale, scale,
             model};
  kernel.ib = ibm_.field(L);
  kernel.bc_u = l.bc_u;
  kernel.src = src;
  kernel.links = l.links;
  Kokkos::parallel_for("lattiflow::block_stream_collide", Policy(0, Shape::interior * l.nblocks),
                       kernel);
}

template <class S, class Exec, class Real, int B>
template <class Src>
void RefinedKokkosSolver<S, Exec, Real, B>::store_moments(int L, const FView& g, const ScalarsT& sc, const MView& out, int only,
                   const Src& src) {
  Level& l = levels_[L];
  StoreMoments<S, Real, FView, FlagView, TableView, MView, CellList, NbrView, ScalarsT, B, Src> st{
      g, l.flags, table_, l.mom_cells, out, l.nbr, sc};
  st.omega = l.omega;
  st.lev = Real(std::ldexp(1.0, -L));
  st.bc_u = l.bc_u;
  st.only = only;
  st.src = src;
  st.links = l.links;
  const char* name = only < 0 ? "lattiflow::store_moments" : "lattiflow::store_scalar_moments";
  const Kokkos::RangePolicy<Exec> cells(0, l.mom_cells.extent(0));
  if constexpr (std::is_same_v<Src, SrcT>) {
    if (force_field_on()) {
      Kokkos::parallel_for(name, cells, StoreMomentsForce<Real, decltype(st)>{st});
      return;
    }
  }
  Kokkos::parallel_for(name, cells, st);
}

}  // namespace lattiflow::detail
