// KokkosSolver: two fluids.
// The functions are declared, with comments, in solver_impl.hpp.
#pragma once

#include "lattiflow/detail/uniform/solver_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::wall_phase() {
  const FlagView flags = flags_;
  const TableView table = table_;
  const CView phi = ph_phi_;
  const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  if (!ph_wall_known_) {  // the fluid cells beside a boundary cell
    ph_wall_ = list_cell_values<S::Q, Exec, Real, DeviceT>(cells_, KOKKOS_LAMBDA(const index_t idx) {
      int x, y, z, xs, ys, zs;
      cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
      if (is_boundary(flags(x, y, z))) return false;
      for (int i = 1; i < S::Q; ++i) {
        phase_nbr<S>(i, +1, x, y, z, nx, ny, nz, xs, ys, zs);
        if (is_boundary(flags(xs, ys, zs))) return true;
      }
      return false;
    });
    ph_wall_known_ = true;
  }
  const PhaseParams<Real> pp = phase_params();
  const auto cells = ph_wall_.cells;
  const auto value = ph_wall_.value;
  Kokkos::parallel_for(
      "lattiflow::wall_phase", Kokkos::RangePolicy<Exec>(0, cells.extent(0)), KOKKOS_LAMBDA(const int k) {
        int x, y, z;
        cell_coords<Layout>(cells(k), nx, ny, nz, x, y, z);
        const auto at = [&](const auto& view, int dx, int dy, int dz) {
          return view(wrap(x + dx, nx), wrap(y + dy, ny), S::dim == 3 ? wrap(z + dz, nz) : 0);
        };
        for (int i = 1; i < S::Q; ++i) {
          const CellId id = at(flags, S::cx(i), S::cy(i), S::cz(i));
          if (!is_boundary(id)) continue;
          value(k, i) = phase_in_wall<S, Real>(
              pp, i, phi(x, y, z), table(id).wet,
              [&](int dx, int dy, int dz) { return is_boundary(at(flags, dx, dy, dz)); },
              [&](int dx, int dy, int dz) { return at(phi, dx, dy, dz); });
        }
      });
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::move_phase() {
  Kokkos::parallel_for(
      "lattiflow::phase_move", Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, cells_),
      PhaseMove<S, Real, CView, FlagView>{ph_phi_, ph_phi_next_, {ph_u_[0], ph_u_[1], ph_u_[2]},
                                          {ph_s_[0], ph_s_[1], ph_s_[2]}, flags_,
                                          Real(phase_.mobility), cfg_.nx, cfg_.ny, cfg_.nz});
  std::swap(ph_phi_, ph_phi_next_);
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::add_phase_field(const PhaseField& p) {
  if (kCorrectedEquilibrium<S>)
    throw std::invalid_argument("lattiflow::add_phase_field: two-phase flow does not support the "
                                "corrected equilibrium (Config::equilibrium); use the standard one");
  if (first_order())
    throw std::invalid_argument("lattiflow::add_phase_field: two-phase flow does not support the "
                                "first-order force term (Config::forcing); use the force term guo");
  const auto positive = [](double v, const char* name) {
    if (!(v > 0.0))
      throw std::invalid_argument(std::string("lattiflow::add_phase_field: ") + name +
                                  " must be > 0 (got " + std::to_string(v) + ")");
  };
  positive(p.rho_light, "rho_light");
  positive(p.rho_heavy, "rho_heavy");
  positive(p.nu_light, "nu_light");
  positive(p.nu_heavy, "nu_heavy");
  positive(p.width, "width");
  positive(p.mobility, "mobility");
  if (!(p.sigma >= 0.0))
    throw std::invalid_argument("lattiflow::add_phase_field: sigma must be >= 0");
  const bool volumes = p.scheme == ScalarScheme::Weno5;
  if (!volumes && p.scheme != ScalarScheme::Lattice)
    throw std::invalid_argument("lattiflow::add_phase_field: scheme must be lattice or weno5");
  if (phase_on_ && p.scheme != phase_.scheme)
    throw std::logic_error("lattiflow::add_phase_field: the scheme of the phase cannot change after "
                           "the first call");
  if (volumes) {
    const double most = S::dim == 2 ? 0.5 : 0.375;  // where the diffusion of one forward step is unstable
    if (p.mobility >= most)
      throw std::invalid_argument("lattiflow::add_phase_field: scheme weno5 needs mobility < " +
                                  std::to_string(most) + " (got " + std::to_string(p.mobility) + ")");
    if (std::min({cfg_.nx, cfg_.ny, S::dim == 3 ? cfg_.nz : cfg_.nx}) < kPhaseReach)
      throw std::invalid_argument("lattiflow::add_phase_field: scheme weno5 needs at least 3 cells "
                                  "along each axis");
  }
  phase_ = p;
  if (phase_on_) return;  // new parameters, same state
  const std::size_t need = phase_bytes(), avail = free_device_bytes<Exec>();
  if (need > avail)
    throw std::runtime_error("lattiflow::add_phase_field: needs " +
                             std::to_string(need / 1073741824.0) + " GiB but only " +
                             std::to_string(avail / 1073741824.0) + " GiB is free on " +
                             Exec::name());
  const auto alloc = [&](const char* label) {
    return FView(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), cfg_.nx,
                 cfg_.ny, cfg_.nz, S::Q);
  };
  if (volumes) {
    ph_phi_next_ = CView("lattiflow::phase_phi_next", cfg_.nx, cfg_.ny, cfg_.nz);
    for (int a = 0; a < S::dim; ++a) ph_s_[a] = CView("lattiflow::phase_s", cfg_.nx, cfg_.ny, cfg_.nz);
  } else {
    ph_h_ = alloc("lattiflow::phase_h");
    ph_h_next_ = alloc("lattiflow::phase_h_next");
  }
  ph_phi_ = CView("lattiflow::phase_phi", cfg_.nx, cfg_.ny, cfg_.nz);
  ph_p_ = CView("lattiflow::phase_p", cfg_.nx, cfg_.ny, cfg_.nz);
  for (auto& u : ph_u_) u = CView("lattiflow::phase_u", cfg_.nx, cfg_.ny, cfg_.nz);
  phase_on_ = true;
  set_phase(std::vector<double>(std::size_t(cells_), 0.0));
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_phase(const std::vector<double>& values,
    const std::vector<double>& pressure) {
  phase_check("set_phase");
  for (const auto* v : {&values, &pressure})
    if (v->size() != std::size_t(cells_) && !(v == &pressure && v->empty()))
      throw std::invalid_argument("lattiflow::set_phase: got " + std::to_string(v->size()) +
                                  " values, expected nx*ny*nz = " + std::to_string(cells_));
  HostScalar hv(const_cast<double*>(values.data()), cfg_.nx, cfg_.ny, cfg_.nz);
  auto dv = Kokkos::create_mirror_view_and_copy(Mem(), hv);
  decltype(dv) dp;
  if (!pressure.empty())
    dp = Kokkos::create_mirror_view_and_copy(
        Mem(), HostScalar(const_cast<double*>(pressure.data()), cfg_.nx, cfg_.ny, cfg_.nz));
  fill_phase<S, Exec>(f_, f_next_, ph_h_, ph_h_next_, ph_phi_, ph_p_, ph_u_, flags_, dv, dp,
                      phase_params());
  for (const CView& s : ph_s_)
    if (s.data() != nullptr) Kokkos::deep_copy(s, Real(0));  // known after the first step
  Kokkos::fence();
  time_step_ = flow_step_ = 0;
}

template <class S, class Exec, class Real>
std::vector<double> KokkosSolver<S, Exec, Real>::phase() const {
  phase_check("phase");
  std::vector<double> out(static_cast<std::size_t>(cells_));
  ScalarView d("lattiflow::phi", cfg_.nx, cfg_.ny, cfg_.nz);
  phase_outputs(d, ScalarView(), ScalarView(), VectorView());
  Kokkos::deep_copy(HostScalar(out.data(), cfg_.nx, cfg_.ny, cfg_.nz), d);
  return out;
}

template <class S, class Exec, class Real>
std::vector<double> KokkosSolver<S, Exec, Real>::pressure() const {
  if (!phase_on_) {
    std::vector<double> out = density();
    for (double& v : out) v /= 3.0;
    return out;
  }
  std::vector<double> out(static_cast<std::size_t>(cells_));
  ScalarView d("lattiflow::p", cfg_.nx, cfg_.ny, cfg_.nz);
  phase_outputs(ScalarView(), ScalarView(), d, VectorView());
  Kokkos::deep_copy(HostScalar(out.data(), cfg_.nx, cfg_.ny, cfg_.nz), d);
  return out;
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::phase_params() const -> PhaseParams<Real> {
  const PhaseField& p = phase_;
  PhaseParams<Real> pp;
  pp.rho_l = Real(p.rho_light);
  pp.rho_h = Real(p.rho_heavy);
  pp.nu_l = Real(p.nu_light);
  pp.nu_h = Real(p.nu_heavy);
  pp.set_interface(p.sigma, p.width);
  pp.omega_phi = Real(1.0 / (3.0 * p.mobility + 0.5));
  for (int k = 0; k < 3; ++k) {
    pp.g[k] = Real(gravity_[k]);
    pp.f[k] = Real(force_[k]);
  }
  return pp;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::phase_check_support() const {
  const auto no = [](const char* what) {
    throw std::logic_error(std::string("lattiflow::run: ") + what +
                           " cannot be combined with a phase field");
  };
  if (!scalars_.empty()) no("scalars");
  if (sponge_sig_.data() != nullptr) no("sponge layers (set_sponge)");
  if (rot_.data() != nullptr)
    no("a rotation that differs from plane to plane (set_rotation_profile, a Stokes drift)");
  if (force_field_[0].data() != nullptr) no("a body force per cell (set_body_force_field)");
  if (!ibm_.empty()) no("immersed (IBM) bodies");
  if (pm_.active()) no("moving porous shapes");
  if (!link_qs_.empty()) no("interpolated bounce-back bodies (use WallMethod::Staircase)");
  if (cfg_.smagorinsky != 0.0) no("the Smagorinsky model");
  for (CellId c : ids_host_) {
    if (c >= kFirstPorousId) no("porous zones");
    if (is_boundary(c) && table_host_(c).type == kBcPressure) no("Pressure boundaries");
    if (is_boundary(c) && table_host_(c).type == kBcOutflow) no("Outflow boundaries");
    if (is_boundary(c) && *adjoint_unsupported_bc(table_host_(c))) no(adjoint_unsupported_bc(table_host_(c)));
  }
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::phase_outputs(const ScalarView& phi, const ScalarView& rho,
    const ScalarView& p,
    const VectorView& u) const {
  compute_phase_outputs<S, Exec>(ph_phi_, ph_p_, ph_u_, flags_, table_, phase_params(), phi, rho,
                                 p, u);
  Kokkos::fence();
}

}  // namespace lattiflow::detail
