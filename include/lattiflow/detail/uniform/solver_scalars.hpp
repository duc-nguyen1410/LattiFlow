// KokkosSolver: scalars of the lattice scheme.
// The functions are declared, with comments, in solver_impl.hpp.
#pragma once

#include "lattiflow/detail/uniform/solver_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real>
int KokkosSolver<S, Exec, Real>::add_scalar(double diffusivity) {
  if (!(diffusivity > 0.0))
    throw std::invalid_argument("lattiflow::add_scalar: diffusivity must be > 0");
  if (int(scalars_.size()) >= kMaxScalars)
    throw std::runtime_error("lattiflow::add_scalar: at most " + std::to_string(kMaxScalars) +
                             " scalars are supported");
  const std::size_t need = scalar_bytes();
  const std::size_t avail = free_device_bytes<Exec>();
  if (need > avail)
    throw std::runtime_error("lattiflow::add_scalar: needs " + std::to_string(need / 1073741824.0) +
                             " GiB but only " + std::to_string(avail / 1073741824.0) +
                             " GiB is free on " + Exec::name());
  const auto alloc = [&](const char* label, int n4) {
    return FView(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), cfg_.nx,
                 cfg_.ny, cfg_.nz, n4);
  };
  ScalarField f;
  f.h = alloc("lattiflow::h", SS::Q);
  f.h_next = alloc("lattiflow::h_next", SS::Q);
  f.c = CView("lattiflow::c", cfg_.nx, cfg_.ny, cfg_.nz);
  f.diffusivity = diffusivity;
  f.omega = Real(1.0 / (diffusivity / SS::cs2 + 0.5));
  scalars_.push_back(f);
  const int s = int(scalars_.size()) - 1;
  set_scalar_uniform(0.0, s);
  return s;
}

template <class S, class Exec, class Real>
int KokkosSolver<S, Exec, Real>::add_scalar(double diffusivity, ScalarScheme scheme,
    double turbulent_prandtl, int finer) {
  check_turbulent_prandtl(turbulent_prandtl, cfg_.smagorinsky);
  if (finer != 1 && finer != 2 && finer != 4)
    throw std::invalid_argument("lattiflow::add_scalar: finer must be 1, 2 or 4");
  if (finer > 1 && (scheme != ScalarScheme::Weno5 || turbulent_prandtl > 0.0))
    throw std::invalid_argument("lattiflow::add_scalar: finer needs the scheme weno5 without turbulent_prandtl");
  if (finer > 1 && fine_.r > 1 && fine_.r != finer)
    throw std::invalid_argument("lattiflow::add_scalar: all scalars on finer cells need the same finer, here " +
                                std::to_string(fine_.r));
  if (scheme == ScalarScheme::Lattice) {
    const int s = add_scalar(diffusivity);
    scalars_[s].prandtl = turbulent_prandtl;
    return s;
  }
  if (!(diffusivity > 0.0))
    throw std::invalid_argument("lattiflow::add_scalar: diffusivity must be > 0");
  fv_check_diffusivity(diffusivity, "add_scalar");
  if (int(scalars_.size()) >= kMaxScalars)
    throw std::runtime_error("lattiflow::add_scalar: at most " + std::to_string(kMaxScalars) +
                             " scalars are supported");
  const std::size_t need = fv_scalar_bytes() + (any_fv() ? 0 : fv_work_bytes()) +
                           (finer > 1 ? fine_bytes(finer, fine_.r == 1) : 0);
  const std::size_t avail = free_device_bytes<Exec>();
  if (need > avail)
    throw std::runtime_error("lattiflow::add_scalar: needs " + std::to_string(need / 1073741824.0) +
                             " GiB but only " + std::to_string(avail / 1073741824.0) +
                             " GiB is free on " + Exec::name());
  ScalarField f;
  if (any_reaction())
    throw std::logic_error("lattiflow::add_scalar: a lattice scalar has a reaction (set_reaction), which cannot be "
                           "combined with a finite-volume scalar yet: give all scalars a finite-volume scheme");
  f.fv = true;
  f.scheme = scheme;
  f.h = FView("lattiflow::h_fv", cfg_.nx, cfg_.ny, cfg_.nz, 0);
  f.h_next = f.h;
  f.c = CView("lattiflow::c", cfg_.nx, cfg_.ny, cfg_.nz);
  f.c_mid = CView("lattiflow::c_mid", cfg_.nx, cfg_.ny, cfg_.nz);
  f.c_prev = CView("lattiflow::c_prev", cfg_.nx, cfg_.ny, cfg_.nz);
  f.diffusivity = diffusivity;
  f.prandtl = turbulent_prandtl;
  if (turbulent_prandtl > 0.0 && !fv_nut_.data())
    fv_nut_ = CView("lattiflow::fv_eddy_viscosity", cfg_.nx, cfg_.ny, cfg_.nz);
  if (!fv_c1_.data()) {  // work buffers shared by the finite-volume scalars
    fv_c1_ = CView("lattiflow::fv_c1", cfg_.nx, cfg_.ny, cfg_.nz);
    fv_c2_ = CView("lattiflow::fv_c2", cfg_.nx, cfg_.ny, cfg_.nz);
    fv_rho_ = DensityView("lattiflow::fv_rho", cfg_.nx, cfg_.ny, cfg_.nz);
    fv_rho1_ = DensityView("lattiflow::fv_rho1", cfg_.nx, cfg_.ny, cfg_.nz);
    fv_ex_ = CView("lattiflow::fv_exchange", cfg_.nx, cfg_.ny, cfg_.nz);
    fv_js_ = FView("lattiflow::fv_links", cfg_.nx, cfg_.ny, cfg_.nz, S::dim);
  }
  if (finer > 1) fine_setup(f, finer);
  scalars_.push_back(f);
  return int(scalars_.size()) - 1;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_scalar_bounds(int s, double lower, double upper) {
  ScalarField& sc = fv_field(s, "set_scalar_bounds");
  fv_check_bounds(lower, upper);
  if (fv_bounded(sc.scheme, lower, upper) && !fv_anti_.data()) {
    const std::size_t avail = free_device_bytes<Exec>();
    if (fv_anti_bytes() > avail)
      throw std::runtime_error("lattiflow::set_scalar_bounds: needs " +
                               std::to_string(fv_anti_bytes() / 1073741824.0) + " GiB but only " +
                               std::to_string(avail / 1073741824.0) + " GiB is free on " + Exec::name());
    fv_anti_ = FView("lattiflow::fv_anti", cfg_.nx, cfg_.ny, cfg_.nz, S::dim + 1);
  }
  sc.lo = lower;
  sc.hi = upper;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_scalar_uniform(double value, int s) {
  ScalarField& sc = field(s, "set_scalar_uniform");
  forget_fluxes();
  if (is_ice(s)) {
    Kokkos::deep_copy(sc.c, Real(value));
    fill_heat();
    return;
  }
  if (sc.fv) {
    Kokkos::deep_copy(sc.c, Real(value));
    fine_fill(sc.fine, sc.c);
    fv_reset_midpoint(sc);
    sc.have_prev = false;
    if (is_ice_salt(s)) fill_heat(true);
    Kokkos::fence();
    return;
  }
  with_reactions(s, [&] {
    with_start_forcing([&](const auto& F) {
      fill_scalar<S, SS, Exec>(sc.h, sc.h_next, sc.c, f_, flags_, table_, F,
                               state_viscosity_, ScalarView(), value, sources(), s,
                               adj_.state_alpha(), sc.reference);
    });
  });
  Kokkos::fence();
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_scalar(const std::vector<double>& values, int s) {
  ScalarField& sc = field(s, "set_scalar");
  forget_fluxes();
  if (sc.fine.data() && values.size() == sc.fine.size()) {
    set_fine_scalar(values, sc);
    if (is_ice_salt(s)) fill_heat(true);
    Kokkos::fence();
    return;
  }
  if (values.size() != std::size_t(cells_))
    throw std::invalid_argument("lattiflow::set_scalar: got " + std::to_string(values.size()) +
                                " values, expected nx*ny*nz = " + std::to_string(cells_));
  HostScalar hv(const_cast<double*>(values.data()), cfg_.nx, cfg_.ny, cfg_.nz);
  auto dv = Kokkos::create_mirror_view_and_copy(Mem(), hv);
  if (is_ice(s)) {
    Kokkos::deep_copy(sc.c, to_cells(values.data(), "lattiflow::scalar_values"));
    fill_heat();
    return;
  }
  if (sc.fv) {
    Kokkos::deep_copy(sc.c, cells_from<Real, CView, Exec>(dv, cfg_.nx, cfg_.ny, cfg_.nz,
                                                          "lattiflow::scalar_values"));
    fine_fill(sc.fine, sc.c);
    fv_reset_midpoint(sc);
    sc.have_prev = false;
    if (is_ice_salt(s)) fill_heat(true);
    Kokkos::fence();
    return;
  }
  with_reactions(s, [&] {
    with_start_forcing([&](const auto& F) {
      fill_scalar<S, SS, Exec>(sc.h, sc.h_next, sc.c, f_, flags_, table_, F,
                               state_viscosity_, dv, 0.0, sources(), s, adj_.state_alpha(), sc.reference);
    });
  });
  Kokkos::fence();
}

template <class S, class Exec, class Real>
std::vector<double> KokkosSolver<S, Exec, Real>::scalar(int s) const {
  const ScalarField& sc = field(s, "scalar");
  std::vector<double> out(static_cast<std::size_t>(cells_));
  ScalarView d("lattiflow::scalar", cfg_.nx, cfg_.ny, cfg_.nz);
  compute_scalar<SS, Exec>(sc.h, flags_, table_, d, s, stored_value(s));
  values_in_ice(s, d);
  Kokkos::deep_copy(HostScalar(out.data(), cfg_.nx, cfg_.ny, cfg_.nz), d);
  return out;
}

template <class S, class Exec, class Real>
double KokkosSolver<S, Exec, Real>::total_scalar(int s) const {
  const ScalarField& sc = field(s, "total_scalar");
  if (is_ice_salt(s)) return total_salt();
  if (sc.fv) return fv_total(sc.c);
  if (is_ice(s)) return total_heat();
  if (source_on(s)) return sum_cells<Exec>(sc.c, flags_);  // sum_i h_i = C + Q/2 there
  return sum_populations<SS, Exec>(sc.h, flags_);
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::field(int s, const char* what) const -> const ScalarField& {
  if (scalars_.empty())
    throw std::logic_error(std::string("lattiflow::") + what +
                           ": call add_scalar(diffusivity) first");
  if (s < 0 || s >= int(scalars_.size()))
    throw std::out_of_range(std::string("lattiflow::") + what + ": scalar index " +
                            std::to_string(s) + " out of range (have " +
                            std::to_string(scalars_.size()) + ")");
  return scalars_[s];
}

}  // namespace lattiflow::detail
