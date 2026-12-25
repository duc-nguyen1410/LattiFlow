// The kernels of KokkosSolver's time step: stream_collide() and run_phase_steps().
// Defined here and not in the class: compiling these kernels is by far the slowest part of
// the build. Only the units generated from src/uniform_advance.cpp.in include this file,
// each for a part of the kernels (CMakeLists.txt), so they compile in parallel.
#pragma once

#include "lattiflow/detail/solver_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real>
template <bool General, bool Scalars, bool Sources, class Model, class Force>
void KokkosSolver<S, Exec, Real>::stream_collide(const Force& F, const Model& model) {
  // without sources the kernels get the base parts only (no force per cell, no
  // sponge, no source members)
  using FK = std::conditional_t<Sources, Force, ForcingBase<Real, CView>>;
  // the finite-volume scalars are left out (weno_scalar.hpp, LatticeScalarsOnly)
  using SKBase = std::conditional_t<Sources, ScalarSetT, ScalarSetBase<SS, Real, FView, CView>>;
  using SK = LatticeScalarsOnly<SKBase, Real, CView>;
  using Kernel = std::conditional_t<
      kIsHrr<Model>,
      HrrStreamCollide<S, Real, FView, FlagView, TableView, FK, SK, LinkIdx, LinkQ, General,
                       Scalars, Model, Sources>,
      StreamCollide<S, Real, FView, FlagView, TableView, FK, SK, LinkIdx, LinkQ, General,
                    Scalars, Model, Sources>>;
  ScalarSetT set;
  set.n = int(scalars_.size());
  if constexpr (Sources) set.src = sources();
  SK sk;
  for (int s = 0; s < set.n; ++s) {
    if (scalars_[s].fv) {
      sk.fv[s] = scalars_[s].c_mid;
      continue;
    }
    set.h_in[s] = scalars_[s].h;
    set.h_out[s] = scalars_[s].h_next;
    set.omega[s] = scalars_[s].omega;
    // only buoyant scalars and scalars with a source term need C stored
    if (s < F.n || set.src.on[s]) set.c_out[s] = scalars_[s].c;
  }
  static_cast<SKBase&>(sk) = set;
  Kokkos::parallel_for(
      "lattiflow::stream_collide", Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, cells_),
      Kernel{f_, f_next_, flags_, table_, FK(F), sk, link_row_, link_q_, omega_, cfg_.nx,
             cfg_.ny, cfg_.nz, model, bc_u_});
}

template <class S, class Exec, class Real>
template <class Model>
void KokkosSolver<S, Exec, Real>::run_phase_steps(int steps, const Model& model) {
  phase_check_support();
  const PhaseParams<Real> pp = phase_params();
  const Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>> cells(0, cells_);
  using Sum = PhaseSum<S, Real, FView, CView, FlagView>;
  using Step = PhaseStreamCollide<S, Real, FView, CView, FlagView, TableView, Model>;
  for (int step = 0; step < steps; ++step) {
    Kokkos::parallel_for("lattiflow::phase_sum", cells,
                         Sum{ph_h_, flags_, ph_phi_, cfg_.nx, cfg_.ny, cfg_.nz});
    Kokkos::parallel_for("lattiflow::phase_stream_collide", cells,
                         Step{f_, ph_h_, f_next_, ph_h_next_, ph_phi_, flags_, table_, pp, ph_p_,
                              ph_u_[0], ph_u_[1], ph_u_[2], cfg_.nx, cfg_.ny, cfg_.nz, model});
    std::swap(f_, f_next_);
    std::swap(ph_h_, ph_h_next_);
  }
}

}  // namespace lattiflow::detail
