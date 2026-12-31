// KokkosSolver: what the adjoint solver reads.
// The functions are declared, with comments, in solver_impl.hpp.
#pragma once

#include "lattiflow/detail/uniform/solver_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real>
std::vector<double> KokkosSolver<S, Exec, Real>::tangent_step(const std::vector<double>& v,
    const std::vector<double>& dalpha,
    const std::vector<double>& dboundary, const std::string& part,
    const std::vector<double>& ddiffusivity,
    const std::vector<double>& dscalar_boundary) const {
  if (!scalars_.empty())
    return sadj_.tangent(adjoint_flow(true), scalar_flow(), adj_, v, dalpha, dboundary, part, ddiffusivity,
                         dscalar_boundary);
  return adj_.tangent(adjoint_flow(), v, dalpha, dboundary, part);
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::scalar_flow() const -> ScalarFlow<FView, CView> {
  no_fv_scalars("adjoint", "the adjoint, tangent or ECS steps");
  ScalarFlow<FView, CView> sf;
  sf.n = int(scalars_.size());
  double f[3] = {force_[0], force_[1], force_[2]};
  const bool gravity = gravity_[0] != 0.0 || gravity_[1] != 0.0 || gravity_[2] != 0.0;
  for (int s = 0; s < sf.n; ++s) {
    const ScalarField& sc = scalars_[s];
    sf.h[s] = sc.h;
    sf.h_next[s] = sc.h_next;
    sf.c[s] = sc.c;
    sf.diffusivity[s] = sc.diffusivity;
    sf.buoy.ref[s] = double(Real(sc.reference));
    if (!gravity || sc.expansion == 0.0) continue;
    sf.buoy.nb = s + 1;
    for (int k = 0; k < 3; ++k) {
      const double b = -gravity_[k] * sc.expansion;
      sf.buoy.b[s][k] = double(Real(b));  // as the kernels see it
      f[k] -= b * sc.reference;
    }
  }
  for (int k = 0; k < 3; ++k) sf.buoy.fb[k] = double(Real(f[k]));
  return sf;
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::adjoint_flow(bool with_scalars,
    bool shape) const -> AdjointFlow<FView, FlagView, TableView> {
  std::string no;
  if (kCorrectedEquilibrium<S>) no = "the corrected equilibrium (Config::equilibrium)";
  else if (first_order()) no = "the first-order force term (Config::forcing)";
  else if (phase_on_) no = "a phase field";
  else if (sponge_sig_.data() != nullptr) no = "sponge layers (set_sponge)";
  else if (rot_.data() != nullptr)
    no = "a rotation that differs from plane to plane (set_rotation_profile, a Stokes drift)";
  else if (force_field_[0].data() != nullptr) no = "a body force per cell (set_body_force_field)";
  else if (any_source()) no = "scalar source terms (set_scalar_source) and reactions (set_reaction)";
  else if (has_viscosity()) no = "a viscosity per cell (set_viscosity)";
  else if (!shape && shape_.active()) no = "shape markers or links (use the shape_* functions)";
  else if (!scalars_.empty() && !with_scalars) no = "scalars";
  else if (!ibm_.empty()) no = "immersed bodies (IBM)";
  else if (pm_.active()) no = "moving porous shapes";
  else if (tracers_.any()) no = "particles (add_particles)";
  else if (ice_.on || !flat_ice_.empty()) no = "ice (add_ice)";
  else if (!link_rows_.empty()) no = "interpolated walls (use WallMethod::Staircase)";
  else if (cfg_.smagorinsky != 0.0) no = "the Smagorinsky model";
  else if (cfg_.collision == Collision::MRT) no = "MRT (use BGK or TRT)";
  else if (cfg_.collision == Collision::HRR) no = "HRR (use BGK or TRT)";
  for (CellId id : ids_host_) {
    if (no.empty() && id >= kFirstPorousId) no = "porous zones (use set_brinkman)";
    if (no.empty() && is_boundary(id) && table_host_(id).type == kBcOutflow)
      no = "Outflow boundaries (use a Pressure outlet)";
    if (no.empty() && is_boundary(id)) no = adjoint_unsupported_bc(table_host_(id));
    for (std::size_t s = 0; no.empty() && with_scalars && is_boundary(id) && s < scalars_.size(); ++s)
      if (table_host_(id).scalar_type[s] == kScFlux || table_host_(id).scalar_type[s] == kScRobin)
        no = "Flux / Robin scalar boundaries";
  }
  return {f_, flags_, table_, table_host_, &ids_host_, cfg_, {force_[0], force_[1], force_[2]}, no};
}

}  // namespace lattiflow::detail
