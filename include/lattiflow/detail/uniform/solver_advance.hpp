// The kernels of KokkosSolver's time step: stream_collide() and run_phase_steps().
// Defined here and not in the class: compiling these kernels is by far the slowest part of
// the build. Only the units generated from src/uniform_advance.cpp.in include this file,
// each for a part of the kernels (CMakeLists.txt), so they compile in parallel.
#pragma once

#include "lattiflow/detail/uniform/flow_flux.hpp"
#include "lattiflow/detail/uniform/solver_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real>
template <bool General, bool Scalars, bool Sources, class Model, class Force>
void KokkosSolver<S, Exec, Real>::stream_collide(const Force& F, const Model& model) {
  if constexpr (Scalars && Sources) {
    if (any_reaction()) return stream_collide_set<General, Scalars, Sources, true>(F, model);
  }
  stream_collide_set<General, Scalars, Sources, false>(F, model);
}

template <class S, class Exec, class Real>
template <bool General, bool Scalars, bool Sources, bool React, class Model, class Force>
void KokkosSolver<S, Exec, Real>::stream_collide_set(const Force& F, const Model& model) {
  using ScalarSetK = ScalarSet<SS, Real, FView, CView, React>;
  // without sources the kernels get the base parts only (no force per cell, no
  // sponge, no source members)
  using FK = std::conditional_t<Sources, Force, ForcingBase<Real, CView>>;
  // the finite-volume scalars are left out (weno_scalar.hpp, LatticeScalarsOnly)
  using SKBase = std::conditional_t<Sources, ScalarSetK, ScalarSetBase<SS, Real, FView, CView>>;
  using SKLattice = LatticeScalarsOnly<SKBase, Real, CView>;
  using SK = std::conditional_t<kIsEddy<Model>, EddyScalars<SKLattice, CView>, SKLattice>;
  ScalarSetK set;
  set.n = int(scalars_.size());
  if constexpr (Sources) set.src = sources();
  if constexpr (React) set.react = reactions();
  SK sk;
  for (int s = 0; s < set.n; ++s) {
    if (scalars_[s].fv) {
      sk.fv[s] = scalars_[s].c_mid;
      continue;
    }
    set.h_in[s] = scalars_[s].h;
    set.h_out[s] = scalars_[s].h_next;
    set.omega[s] = scalars_[s].omega;
    set.ref[s] = Real(scalars_[s].reference);
    // only buoyant scalars and scalars with a source term need C stored
    if (s < F.n || set.src.on[s]) set.c_out[s] = scalars_[s].c;
  }
  static_cast<SKBase&>(sk) = set;
  if constexpr (kIsEddy<Model>) sk.sum = fv_nut_;
  if (General && has_boundaries_ && kOnCpu<Exec>) find_near();
  const auto make = [&](auto general, auto force, const auto& ids, const auto& own_ids) {
    using Ids = std::decay_t<decltype(ids)>;
    using OwnIds = std::decay_t<decltype(own_ids)>;
    constexpr bool kGeneral = decltype(general)::value;  // of this kernel
    using FKernel = std::conditional_t<decltype(force)::value, FK, NoForcing>;
    using Kernel = std::conditional_t<
        kIsHrr<Model>,
        HrrStreamCollide<S, Real, FView, Ids, TableView, FKernel, SK, LinkIdx, LinkQ, kGeneral,
                         Scalars, Model, Sources, OwnIds>,
        StreamCollide<S, Real, FView, Ids, TableView, FKernel, SK, LinkIdx, LinkQ, kGeneral,
                      Scalars, Model, Sources, OwnIds>>;
    return Kernel{f_,     f_next_, ids,     table_,  FKernel(F), sk,    link_row_, link_q_,
                  omega_, cfg_.nx, cfg_.ny, cfg_.nz, model,      bc_u_, own_ids,   jump_};
  };
  // not for D3Q27 on a GPU, where one more kernel compiles for ten minutes
  constexpr bool kMayBePlain = !Scalars && !Sources && (S::Q < 27 || kOnCpu<Exec>);
  // Finite-volume scalars alone, on a GPU: the mass flux of the links in the same kernel.
  if constexpr (!kOnCpu<Exec> && !Scalars && !kIsHrr<Model> && S::Q < 27) {
    if (flux_sum_ != FluxSum::Off) {
      const auto both = [&](auto general, auto force, const auto& ids, const auto& own_ids) {
        const auto flow = make(general, force, ids, own_ids);
        return FlowAndFlux<S, Real, std::decay_t<decltype(flow)>, FView, FlagView>{
            flow, fv_js_, has_boundaries_ ? inner_ids_ : FlagView(), flux_sum_ == FluxSum::Start};
      };
      step_cells<Exec, General, kMayBePlain>("lattiflow::stream_collide_flux", cells_, both, flags_,
                                             inner_ids_, near_cells_, has_boundaries_,
                                             any_force() || F.n > 0);
      flux_sum_ = FluxSum::Off;  // done
      return;
    }
  }
  step_cells<Exec, General, kMayBePlain>("lattiflow::stream_collide", cells_, make, flags_,
                                         inner_ids_, near_cells_, has_boundaries_,
                                         any_force() || F.n > 0);
}

template <class S, class Exec, class Real>
template <class Model>
void KokkosSolver<S, Exec, Real>::run_phase_steps(int steps, const Model& model) {
  phase_check_support();
  const PhaseParams<Real> pp = phase_params();
  const Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>> cells(0, cells_);
  using Sum = PhaseSum<S, Real, FView, CView, FlagView>;
  if (has_boundaries_ && kOnCpu<Exec>) find_near();
  const bool angles = any_contact_angle();
  CellValues<Real, DeviceT> walls;  // none: 90 degrees everywhere
  for (int step = 0; step < steps; ++step) {
    if (phase_volumes()) move_phase();
    else
      Kokkos::parallel_for("lattiflow::phase_sum", cells,
                           Sum{ph_h_, flags_, ph_phi_, cfg_.nx, cfg_.ny, cfg_.nz});
    if (angles) {
      wall_phase();
      walls = ph_wall_;
    }
    const auto phase_cells = [&](auto with_angles, auto volumes) {
      const auto make = [&](auto, auto, const auto& ids, const auto& own_ids) {
        using Ids = std::decay_t<decltype(ids)>;
        using OwnIds = std::decay_t<decltype(own_ids)>;
        return PhaseStreamCollide<S, Real, FView, CView, Ids, TableView, Model, OwnIds,
                                  decltype(with_angles)::value, decltype(volumes)::value>{
            f_,       ph_h_,    f_next_,  ph_h_next_, ph_phi_, ids,     table_, pp,     ph_p_,
            ph_u_[0], ph_u_[1], ph_u_[2], cfg_.nx,    cfg_.ny, cfg_.nz, model,  own_ids,
            walls,    {ph_s_[0], ph_s_[1], ph_s_[2]}};
      };
      step_cells<Exec, true, false>("lattiflow::phase_stream_collide", cells_, make, flags_,
                                    inner_ids_, near_cells_, has_boundaries_, true);
    };
    if (phase_volumes()) {
      if (angles) phase_cells(std::true_type{}, std::true_type{});
      else phase_cells(std::false_type{}, std::true_type{});
    } else {
      if (angles) phase_cells(std::true_type{}, std::false_type{});
      else phase_cells(std::false_type{}, std::false_type{});
    }
    std::swap(f_, f_next_);
    std::swap(ph_h_, ph_h_next_);
  }
}

}  // namespace lattiflow::detail
