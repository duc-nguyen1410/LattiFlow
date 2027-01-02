// KokkosSolver: body force, buoyancy, sources, reactions, viscosity per cell, sponge layer.
// The functions are declared, with comments, in solver_impl.hpp.
#pragma once

#include "lattiflow/detail/uniform/solver_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_body_force_field(const std::vector<double>& f) {
  const std::size_t n = std::size_t(cells_);
  if (!f.empty() && f.size() != n * S::dim)
    throw std::invalid_argument("lattiflow::set_body_force_field: got " + std::to_string(f.size()) +
                                " values, expected dim*nx*ny*nz = " + std::to_string(n * S::dim));
  bool any = false;
  for (double v : f) {
    if (!std::isfinite(v))
      throw std::invalid_argument("lattiflow::set_body_force_field: the force must be finite");
    any = any || v != 0.0;
  }
  // New views: state_forcing_ keeps the old ones until the next step.
  for (int k = 0; k < S::dim; ++k) {
    force_base_[k] = any ? to_cells(f.data() + k * n, "lattiflow::body_force_field") : CView();
    if (!has_force_formula()) force_field_[k] = force_base_[k];
  }
  Kokkos::fence();
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_body_force_formula(const std::vector<Formula>& force) {
  check_force_formula(force, S::dim, int(scalars_.size()));
  change_force([&] { force_formula_ = force; });
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_scalar_source(int s, const ScalarSource& src) {
  ScalarField& sc = field(s, "set_scalar_source");
  if (!src.field.empty() && src.field.size() != std::size_t(cells_))
    throw std::invalid_argument("lattiflow::set_scalar_source: field has " +
                                std::to_string(src.field.size()) +
                                " values, expected nx*ny*nz = " + std::to_string(cells_));
  const ScalarSourcesT before = sources();
  if (!before.on[s]) refresh_value(s);
  sc.rate = src.rate;
  for (int k = 0; k < 3; ++k) sc.g[k] = k < S::dim ? src.velocity[k] : 0.0;
  const bool any = std::any_of(src.field.begin(), src.field.end(), [](double v) { return v != 0.0; });
  sc.q = any ? to_cells(src.field.data(), "lattiflow::scalar_source") : CView();
  sc.q_formula = Formula();
  shift_source(s, before, sources());
  Kokkos::fence();
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_scalar_source_rate(int s, double rate) {
  ScalarField& sc = field(s, "set_scalar_source_rate");
  const ScalarSourcesT before = sources();
  if (!before.on[s]) refresh_value(s);
  sc.rate = rate;
  shift_source(s, before, sources());
  Kokkos::fence();
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_scalar_source_formula(int s, const Formula& source) {
  ScalarField& sc = field(s, "set_scalar_source_formula");
  if (sc.fv)
    throw std::logic_error("lattiflow::set_scalar_source_formula: finite-volume scalars "
                           "(ScalarScheme::Weno5, Muscl, ...) do not support a source formula yet");
  check_source_formula(source, int(scalars_.size()));
  const ScalarSourcesT before = sources();
  if (!before.on[s]) refresh_value(s);
  sc.q_formula = source;
  sc.q = source.op.empty() ? CView() : CView("lattiflow::scalar_source", cfg_.nx, cfg_.ny, cfg_.nz);
  fill_sources(double(time_step_));
  shift_source(s, before, sources());
  Kokkos::fence();
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_reaction(int s, const Formula& reaction) {
  ScalarField& sc = field(s, "set_reaction");
  check_reaction(reaction, scalars_, s);
  if (sc.fv) {  // fv_react() reads it at the next window
    sc.reaction = reaction;
    sc.q_react = reaction.op.empty() ? CView() : CView("lattiflow::fv_reaction", cfg_.nx, cfg_.ny, cfg_.nz);
    return;
  }
  for (int k = 0; k < int(scalars_.size()); ++k)  // the values that the formula reads
    if (!source_on(k)) refresh_value(k);
  with_reactions(kNoScalar, [&] { sc.reaction = reaction; });
  Kokkos::fence();
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_viscosity(const Formula& nu, double lowest, double highest) {
  if (nu.op.empty()) {
    viscosity_formula_ = Formula();
    nu_rate_ = nu_shear_ = CView();
    return;
  }
  check_viscosity_formula(nu, lowest, highest, int(scalars_.size()));
  check_viscosity_support("set_viscosity");
  for (int s = 0; s < int(scalars_.size()); ++s)  // the values that the formula reads
    if (!source_on(s)) refresh_value(s);
  viscosity_formula_ = nu;
  nu_lowest_ = lowest;
  nu_highest_ = highest;
  nu_fixed_ = formula_is_fixed(nu);
  if (!nu_rate_.data()) nu_rate_ = CView("lattiflow::viscosity_rate", cfg_.nx, cfg_.ny, cfg_.nz);
  if (!formula_has(nu, Formula::ShearRate, Formula::ShearRate)) {
    nu_shear_ = CView();
  } else if (!nu_shear_.data()) {
    nu_shear_ = CView("lattiflow::shear_rate", cfg_.nx, cfg_.ny, cfg_.nz);
    shear_known_ = false;
  }
  update_viscosity();
  Kokkos::fence();
}

template <class S, class Exec, class Real>
std::vector<double> KokkosSolver<S, Exec, Real>::viscosity_field() const {
  std::vector<double> out(std::size_t(cells_), viscosity());
  if (!has_viscosity()) return out;
  if (!nu_fixed_) update_viscosity();
  const auto rate = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), nu_rate_);
  HostScalar h(out.data(), cfg_.nx, cfg_.ny, cfg_.nz);
  for (int x = 0; x < cfg_.nx; ++x)
    for (int y = 0; y < cfg_.ny; ++y)
      for (int z = 0; z < cfg_.nz; ++z) h(x, y, z) = (1.0 / double(rate(x, y, z)) - 0.5) / 3.0;
  return out;
}

template <class S, class Exec, class Real>
long long KokkosSolver<S, Exec, Real>::viscosity_limited() const {
  if (!has_viscosity()) return 0;
  long long n = 0;
  Kokkos::parallel_reduce("lattiflow::viscosity_limited",
                          Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, cells_),
                          viscosity_fill(), n);
  return n;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_sponge(const Sponge& sp) {
  const std::size_t n = std::size_t(cells_);
  const int ns = int(scalars_.size());
  if (!sp.rate.empty() && sp.rate.size() != n)
    throw std::invalid_argument("lattiflow::set_sponge: rate has " + std::to_string(sp.rate.size()) +
                                " values, expected nx*ny*nz = " + std::to_string(n));
  for (double w : sp.directions)
    if (!(w >= 0.0 && w <= 1.0))
      throw std::invalid_argument("lattiflow::set_sponge: directions are factors of the rate, "
                                  "each from 0 to 1 (got " + std::to_string(w) + ")");
  for (double w : sp.rotation)
    if (!(w >= -1.0 && w <= 1.0))
      throw std::invalid_argument("lattiflow::set_sponge: the rotation is a factor of the rate, "
                                  "each component from -1 to 1 (got " + std::to_string(w) + ")");
  bool any = false;
  for (double r : sp.rate) {
    if (!(r >= 0.0 && r < 2.0))
      throw std::invalid_argument(
          "lattiflow::set_sponge: the rate must be >= 0 and below 2 per time step (got " +
          std::to_string(r) + "). A difference to the target shrinks by (1 - rate/2) / (1 + "
          "rate/2) per step: at rate 2 it is gone in one step and the velocity of the cell "
          "can no longer be read from its populations. Use rates well below 1.");
    any = any || r > 0.0;
  }
  if (!sp.velocity_field.empty() && sp.velocity_field.size() != n * S::dim)
    throw std::invalid_argument("lattiflow::set_sponge: the target velocity field has " +
                                std::to_string(sp.velocity_field.size()) +
                                " values, expected dim*nx*ny*nz = " + std::to_string(n * S::dim));
  if (int(sp.scalars.size()) > ns || int(sp.scalar_fields.size()) > ns)
    throw std::invalid_argument("lattiflow::set_sponge: got scalar targets for " +
                                std::to_string(std::max(sp.scalars.size(), sp.scalar_fields.size())) +
                                " scalars, but the solver has " + std::to_string(ns) +
                                " (call add_scalar() first)");
  for (std::size_t s = 0; s < sp.scalar_fields.size(); ++s)
    if (!sp.scalar_fields[s].empty() && sp.scalar_fields[s].size() != n)
      throw std::invalid_argument("lattiflow::set_sponge: the target field of scalar " +
                                  std::to_string(s) + " has " +
                                  std::to_string(sp.scalar_fields[s].size()) +
                                  " values, expected nx*ny*nz = " + std::to_string(n));
  if (any && rot_.data() != nullptr && !plain_sponge(sp.directions, sp.rotation))
    throw std::logic_error("lattiflow::set_sponge: with a rotation that differs from plane to "
                           "plane (set_rotation_profile) the sponge needs the same rate in "
                           "every direction and no rotation of its own");
  const ScalarSourcesT before = sources();
  for (int s = 0; s < ns; ++s)
    if (!before.on[s]) refresh_value(s);
  sponge_sig_ = any ? to_cells(sp.rate.data(), "lattiflow::sponge_rate") : CView();
  sponge_max_ = any ? *std::max_element(sp.rate.begin(), sp.rate.end()) : 0.0;
  const bool profile = any && !sp.velocity_field.empty();
  for (int k = 0; k < 3; ++k) {
    sponge_u_[k] = k < S::dim ? sp.velocity[k] : 0.0;
    sponge_w_[k] = k < S::dim ? sp.directions[k] : 1.0;
    sponge_w_[3 + k] = S::dim == 3 || k == 2 ? sp.rotation[k] : 0.0;  // 2D: about z
    sponge_uf_[k] = CView();
    if (profile)  // the third component of a 2D profile is zero
      sponge_uf_[k] = k < S::dim ? to_cells(sp.velocity_field.data() + k * n, "lattiflow::sponge_u")
                                 : CView("lattiflow::sponge_u", cfg_.nx, cfg_.ny, cfg_.nz);
  }
  for (int s = 0; s < ns; ++s) {
    ScalarField& sc = scalars_[s];
    const std::size_t k = std::size_t(s);
    sc.relax = false;
    sc.target = 0.0;
    sc.target_field = CView();
    if (!any) continue;
    if (k < sp.scalar_fields.size() && !sp.scalar_fields[k].empty()) {
      sc.relax = true;
      sc.target_field = to_cells(sp.scalar_fields[k].data(), "lattiflow::sponge_c");
    } else if (k < sp.scalars.size() && !std::isnan(sp.scalars[k])) {
      sc.relax = true;
      sc.target = sp.scalars[k];
    }
  }
  const ScalarSourcesT after = sources();
  for (int s = 0; s < ns; ++s) shift_source(s, before, after);
  update_rotation_target();
  Kokkos::fence();
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_rotation_profile(const std::vector<double>& f) {
  if (f.empty()) {
    rot_ = RotView();
    update_rotation_target();
    return;
  }
  if (S::dim != 3)
    throw std::invalid_argument("lattiflow::set_rotation_profile: a rotation that differs from "
                                "plane to plane of the z axis needs a 3D solver");
  if (f.size() != std::size_t(3) * cfg_.nz)
    throw std::invalid_argument("lattiflow::set_rotation_profile: got " +
                                std::to_string(f.size()) + " values, expected 3*nz = " +
                                std::to_string(3 * cfg_.nz));
  for (double v : f)
    if (!(v > -2.0 && v < 2.0))
      throw std::invalid_argument(
          "lattiflow::set_rotation_profile: each component of the Coriolis parameter must be "
          "below 2 in size, per time step (got " + std::to_string(v) + ")");
  if (sponge_sig_.data() != nullptr &&
      !plain_sponge({sponge_w_[0], sponge_w_[1], sponge_w_[2]},
                    {sponge_w_[3], sponge_w_[4], sponge_w_[5]}))
    throw std::logic_error("lattiflow::set_rotation_profile: cannot be combined with a sponge "
                           "whose rate differs between the directions or that has a rotation "
                           "of its own (a drag, a uniform rotation)");
  // The rate of a plane is its largest component, as for the uniform rotation
  // of Sponge: the same numbers reach the kernel when all planes are equal.
  // A new view: state_forcing_ keeps the old one until the next step.
  Kokkos::View<Real* [4], DeviceT> dev("lattiflow::rotation_profile", cfg_.nz);
  auto host = Kokkos::create_mirror_view(dev);
  for (int z = 0; z < cfg_.nz; ++z) {
    const double* v = f.data() + 3 * z;
    const double rate = std::max({std::abs(v[0]), std::abs(v[1]), std::abs(v[2])});
    host(z, 0) = Real(rate);
    for (int k = 0; k < 3; ++k) host(z, 1 + k) = rate > 0.0 ? Real(v[k] / rate) : Real(0);
  }
  Kokkos::deep_copy(dev, host);
  rot_ = dev;
  update_rotation_target();
  Kokkos::fence();
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_gravity(double gx, double gy, double gz) {
  gravity_[0] = gx;
  gravity_[1] = gy;
  gravity_[2] = S::dim == 3 ? gz : 0.0;
  // The value per cell of a scalar is kept only while a force or source reads it.
  for (int s = 0; s < int(scalars_.size()); ++s)
    if (!source_on(s)) refresh_value(s);
  Kokkos::fence();
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_buoyancy(int s, double expansion, double reference) {
  ScalarField& sc = field(s, "set_buoyancy");
  sc.expansion = expansion;
  sc.reference = reference;
  // The stored per-cell value is only kept up to date for buoyant scalars
  // and scalars with a source term: refresh it from the populations.
  if (!source_on(s)) refresh_value(s);
  Kokkos::fence();
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::set_buoyancy_field(int s, const std::vector<double>& b,
    double reference) {
  ScalarField& sc = field(s, "set_buoyancy_field");
  const std::size_t n = std::size_t(cells_);
  if (!b.empty() && b.size() != n * S::dim)
    throw std::invalid_argument("lattiflow::set_buoyancy_field: got " + std::to_string(b.size()) +
                                " values, expected dim*nx*ny*nz = " + std::to_string(n * S::dim));
  if (!std::all_of(b.begin(), b.end(), [](double v) { return std::isfinite(v); }))
    throw std::invalid_argument("lattiflow::set_buoyancy_field: the buoyancy must be finite in every cell");
  change_force([&] {
    for (int k = 0; k < S::dim; ++k)
      sc.buoyancy[k] = b.empty() ? CView() : to_cells(b.data() + k * n, "lattiflow::buoyancy_field");
    sc.buoyancy_reference = reference;
  });
}

template <class S, class Exec, class Real>
bool KokkosSolver<S, Exec, Real>::source_term(int s) const {
  const ScalarField& sc = scalars_[s];
  return sc.rate != 0.0 || sc.g[0] != 0.0 || sc.g[1] != 0.0 || sc.g[2] != 0.0 ||
         sc.q.data() != nullptr || (sponge_sig_.data() != nullptr && sc.relax) ||
         (in_reaction(s) && !sc.fv) || formula_names(viscosity_formula_, s);
}

template <class S, class Exec, class Real>
bool KokkosSolver<S, Exec, Real>::any_stress() const {
  for (int id = 0; id < kMaxBoundaryIds; ++id) {
    const BcEntry<Real>& b = table_host_(id);
    if (b.sx != Real(0) || b.sy != Real(0) || b.sz != Real(0)) return true;
  }
  return false;
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::sources() const -> ScalarSourcesT {
  ScalarSourcesT src;
  for (int s = 0; s < int(scalars_.size()); ++s) {
    const ScalarField& sc = scalars_[s];
    src.on[s] = source_on(s);
    src.rate[s] = Real(sc.rate);
    for (int k = 0; k < 3; ++k) src.g[s][k] = Real(sc.g[k]);
    src.q[s] = sc.q;
    src.relax[s] = sponge_sig_.data() != nullptr && sc.relax;
    src.target[s] = Real(sc.target);
    src.tf[s] = sc.target_field;
  }
  src.sig = sponge_sig_;
  return src;
}

template <class S, class Exec, class Real>
template <class Change>
void KokkosSolver<S, Exec, Real>::with_reactions(int fresh, const Change& change) {
  std::array<CView, kMaxScalars> before;
  for (int s = 0; s < int(scalars_.size()); ++s)
    if (reacts(s) && s != fresh && fresh != kAllScalars)
      before[s] = reaction_rate(s);
  change();
  for (int s = 0; s < int(scalars_.size()); ++s) {
    const CView after = reacts(s) ? reaction_rate(s) : CView();
    if (before[s].data() == nullptr && after.data() == nullptr) continue;
    with_output_forcing([&](const auto& F) {
      shift_reaction<S, SS, Exec>(scalars_[s].h, f_, flags_, table_, F, state_viscosity_, before[s],
                                  after);
    });
  }
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::fill_scalars_again() {
  ScalarView v;
  for (int s = 0; s < int(scalars_.size()); ++s) {
    ScalarField& sc = scalars_[s];
    if (sc.fv) continue;  // no populations
    if (is_ice(s)) {
      fill_heat();  // its populations hold the heat of water and ice
      continue;
    }
    if (!v.data()) v = ScalarView("lattiflow::scalar_values", cfg_.nx, cfg_.ny, cfg_.nz);
    compute_scalar<SS, Exec>(sc.h, flags_, table_, v, s, stored_value(s));
    with_output_forcing([&](const auto& F) {  // the flow has been filled with this force
      fill_scalar<S, SS, Exec>(sc.h, sc.h_next, sc.c, f_, flags_, table_, F,
                               state_viscosity_, v, 0.0, sources(), s, adj_.state_alpha(), sc.reference);
    });
  }
  Kokkos::fence();
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::shift_source(int s, const ScalarSourcesT& before,
    const ScalarSourcesT& after) {
  if ((!before.on[s] && !after.on[s]) || scalars_[s].fv || is_ice(s)) return;
  with_output_forcing([&](const auto& F) {
    shift_scalar_source<S, SS, Exec>(scalars_[s].h, scalars_[s].c, f_, flags_, table_,
                                     F, state_viscosity_, before, after, s);
  });
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::forcing() const -> ForcingT {
  ForcingT F;
  double f[3] = {force_[0], force_[1], force_[2]};
  const bool gravity = gravity_[0] != 0.0 || gravity_[1] != 0.0 || gravity_[2] != 0.0;
  for (int s = 0; gravity && s < int(scalars_.size()); ++s) {
    const ScalarField& sf = scalars_[s];
    if (sf.expansion == 0.0) continue;
    F.n = s + 1;
    for (int k = 0; k < 3; ++k) {
      const double b = -gravity_[k] * sf.expansion;  // F += b (C - C0)
      F.b[s][k] = Real(b);
      f[k] -= b * sf.reference;
    }
  }
  for (int s = 0; s < F.n; ++s) F.c[s] = buoyant_value(s);
  for (int k = 0; k < 3; ++k) {
    F.f[k] = Real(f[k]);
    F.ff[k] = force_field_[k];
  }
  if (!ibm_.empty() || pm_.active()) {
    F.ibm = true;
    for (int k = 0; k < 3; ++k) F.ib[k] = ib_field_[k];
  }
  if (sponge_sig_.data() != nullptr) {
    F.sponge = true;
    F.sig = sponge_sig_;
    for (int k = 0; k < 6; ++k) F.w[k] = Real(sponge_w_[k]);
    for (int k = 0; k < 3; ++k) {
      F.ut[k] = Real(sponge_u_[k]);
      F.utf[k] = sponge_uf_[k];
    }
  }
  if (rot_.data() != nullptr && F.sponge)  // the target of ForcingRot (update_rotation_target)
    for (int k = 0; k < 3; ++k) {
      F.ut[k] = Real(0);
      F.utf[k] = rot_ut_[k];
    }
  return F;
}

template <class S, class Exec, class Real>
bool KokkosSolver<S, Exec, Real>::plain_sponge(const std::array<double, 3>& directions,
    const std::array<double, 3>& rotation) {
  for (int k = 0; k < 3; ++k)
    if ((k < S::dim && directions[k] != 1.0) || rotation[k] != 0.0) return false;
  return true;
}

template <class S, class Exec, class Real>
template <class Set>
void KokkosSolver<S, Exec, Real>::change_force(const Set& set) {
  const bool before = has_force_formula();
  for (int s = 0; s < int(scalars_.size()); ++s)  // the values that the force reads
    if (!source_on(s)) refresh_value(s);
  set();
  const bool now = has_force_formula();
  for (int k = 0; k < S::dim; ++k) {
    if (!now) force_field_[k] = force_base_[k];
    else if (!before) force_field_[k] = CView("lattiflow::body_force", cfg_.nx, cfg_.ny, cfg_.nz);
    if (!force_reads_flow()) force_prev_[k] = force_prev2_[k] = CView();
    else if (!force_prev_[k].data())
      for (CView* v : {&force_prev_[k], &force_prev2_[k]})
        *v = CView("lattiflow::body_force_prev", cfg_.nx, cfg_.ny, cfg_.nz);
  }
  for (int s = 0; s < int(scalars_.size()); ++s) {
    ScalarField& sc = scalars_[s];
    if (!sc.fv) continue;
    sc.c_force = CView();
    if (force_reads(s)) {
      sc.c_force = CView("lattiflow::c_force", cfg_.nx, cfg_.ny, cfg_.nz);
      Kokkos::deep_copy(sc.c_force, sc.c_mid);
    }
  }
  force_prev_known_ = false;
  Kokkos::fence();
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::update_force(const ForcingT& last, const RotView& rot, double time) {
  const bool in_double = formula_has(force_formula_, Formula::Time, Formula::Time);
  with_rotation(last, rot, [&](const auto& F) {
    if (in_double) fill_force<double>(F, time);
    else fill_force<Real>(F, time);
  });
  force_prev_known_ = true;
}

template <class S, class Exec, class Real>
template <class T, class Force>
void KokkosSolver<S, Exec, Real>::fill_force(const Force& last, double time) {
  ForceFill<S, T, FView, CView, FlagView, TableView, Force> k;
  for (int c = 0; c < int(force_formula_.size()); ++c) k.value.formula[c] = Program<T>(force_formula_[c]);
  k.value.time = time;
  k.flow = force_reads_flow();
  k.velocity = formula_has(force_formula_, Formula::VelocityX, Formula::VelocityZ);
  k.extrapolate = k.flow && force_prev_known_;
  k.f = f_;
  k.flags = flags_;
  k.table = table_;
  k.last = last;
  k.nu = state_viscosity_;
  k.value.n = int(scalars_.size());
  for (int s = 0; s < k.value.n; ++s) {
    k.a.c[s] = scalars_[s].fv ? scalars_[s].c_force : scalars_[s].c;
    k.value.buoyant[s] = scalars_[s].buoyancy[0].data() != nullptr;
    k.value.reference[s] = scalars_[s].buoyancy_reference;
    for (int c = 0; c < S::dim; ++c) k.a.b[s][c] = scalars_[s].buoyancy[c];
  }
  for (int c = 0; c < S::dim; ++c) {
    k.a.base[c] = force_base_[c];
    k.a.force[c] = force_field_[c];
    k.a.prev[c] = force_prev_[c], k.a.prev2[c] = force_prev2_[c];
  }
  k.nx = cfg_.nx, k.ny = cfg_.ny, k.nz = cfg_.nz;
  Kokkos::parallel_for("lattiflow::force_formula",
                       Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, cells_), k);
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::fill_sources(double time) {
  for (const ScalarField& sc : scalars_)
    if (!sc.q_formula.op.empty())
      Kokkos::parallel_for("lattiflow::source_formula",
                           Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, cells_),
                           SourceFill<double, CView, FlagView>{Program<double>(sc.q_formula), time, flags_,
                                                               sc.q, cfg_.nx, cfg_.ny, cfg_.nz});
}

template <class S, class Exec, class Real>
template <class Fill>
void KokkosSolver<S, Exec, Real>::fill_state(const Fill& fill) {
  with_rotation(state_forcing_, state_rot_, fill);
  if (has_force_formula()) {
    force_prev_known_ = false;
    update_force(state_forcing_, state_rot_, 0.0);
    with_rotation(state_forcing_, state_rot_, fill);
  }
  fill_sources(0.0);
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::check_viscosity_support(const char* what) const {
  const char* no = nullptr;
  if (cfg_.smagorinsky != 0.0) no = "the Smagorinsky model (LES)";
  else if (cfg_.collision == Collision::HRR) no = "the HRR collision";
  else if (phase_on_) no = "two fluids (a phase field)";
  else if (any_fv()) no = "finite-volume scalars (ScalarScheme::Weno5, Muscl, ...)";
  else if (pm_.active() || next_porous_ > kFirstPorousId) no = "porous zones and porous shapes";
  else if (shape_.active() || adj_.active() || sadj_.active()) no = "the adjoint";
  if (no)
    throw std::logic_error(std::string("lattiflow::") + what + ": a viscosity per cell "
                           "(set_viscosity) cannot be combined with " + no + " yet");
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::viscosity_fill() const -> ViscosityFill<Real, CView, FlagView> {
  if (nu_shear_.data() != nullptr && !shear_known_) shear_of_velocity();
  ViscosityFill<Real, CView, FlagView> k{Program<Real>(viscosity_formula_), Real(nu_lowest_),
                                         Real(nu_highest_), omega_, flags_, {}, nu_shear_, nu_rate_,
                                         cfg_.nx, cfg_.ny, cfg_.nz};
  for (int s = 0; s < int(scalars_.size()); ++s) k.c[s] = scalars_[s].c;
  return k;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::shear_of_velocity() const {
  constexpr int d = S::dim;
  const PostView u = resolve(FieldRef("velocity"), 1.0, "start_shear").v;
  const PostView sr = buffer("q:start_shear", d * d);
  gradient_quantity<Exec>(GradQuantity::StrainRate, u, flags_, grid_ext(1.0), 1.0, sr);
  const CView shear = nu_shear_;
  for_cells("lattiflow::start_shear", KOKKOS_LAMBDA(int x, int y, int z) {
    double s = 0.0;
    for (int c = 0; c < d * d; ++c) s += sr(c, x, y, z) * sr(c, x, y, z);
    shear(x, y, z) = Real(Kokkos::sqrt(2.0 * s));
  });
  shear_known_ = true;
}

template <class S, class Exec, class Real>
double KokkosSolver<S, Exec, Real>::reaction_speed() const {
  if (std::all_of(scalars_.begin(), scalars_.end(), [](const ScalarField& sc) { return sc.reaction.op.empty(); }))
    return 0.0;
  const int n = int(scalars_.size()), nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  const Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>> cells(0, cells_);
  const FlagView flags = flags_;
  Kokkos::Array<CView, kMaxScalars> cs;
  Kokkos::Array<double, kMaxScalars> h{};  // a hundredth of the largest value
  for (int k = 0; k < n; ++k) {
    const CView c = cs[k] = scalars_[k].c;
    double most = 0.0;
    Kokkos::parallel_reduce(
        "lattiflow::largest_value", cells, KOKKOS_LAMBDA(const index_t idx, double& m) {
          int x, y, z;
          cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
          if (!is_boundary(flags(x, y, z))) m = Kokkos::fmax(m, Kokkos::fabs(double(c(x, y, z))));
        },
        Kokkos::Max<double>(most));
    h[k] = most > 0.0 ? 0.01 * most : 0.01;
  }
  const Reactions<double> react = pack_reactions<double>(scalars_);
  double speed = 0.0;
  Kokkos::parallel_reduce(
      "lattiflow::reaction_speed", cells, KOKKOS_LAMBDA(const index_t idx, double& m) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        if (is_boundary(flags(x, y, z))) return;
        double v[kMaxScalars];
        for (int k = 0; k < n; ++k) v[k] = double(cs[k](x, y, z));
        const auto rate = [&](int s, const double* c) {
          return react.on(s) ? react.rate(s, x, y, z, [&](int k) { return c[k]; }) : 0.0;
        };
        m = Kokkos::fmax(m, reaction_speed_at(n, rate, v, h.data()));
      },
      Kokkos::Max<double>(speed));
  return speed;
}

template <class S, class Exec, class Real>
auto KokkosSolver<S, Exec, Real>::reaction_rate(int s) const -> CView {
  const Reactions<Real> react = reactions();
  CView out("lattiflow::reaction", cfg_.nx, cfg_.ny, cfg_.nz);
  const int n = int(scalars_.size()), nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
  Kokkos::Array<CView, kMaxScalars> cs;
  for (int k = 0; k < n; ++k) cs[k] = scalars_[k].c;
  Kokkos::parallel_for(
      "lattiflow::reaction_rate",
      Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, index_t(nx) * ny * nz),
      KOKKOS_LAMBDA(const index_t idx) {
        int x, y, z;
        cell_coords<Layout>(idx, nx, ny, nz, x, y, z);
        Real v[kMaxScalars];
        for (int k = 0; k < kMaxScalars; ++k) v[k] = k < n ? Real(cs[k](x, y, z)) : Real(0);
        out(x, y, z) = react.rate(s, x, y, z, [&](int k) { return v[k]; });
      });
  return out;
}

template <class S, class Exec, class Real>
void KokkosSolver<S, Exec, Real>::update_rotation_target() {
  for (auto& v : rot_ut_) v = CView();
  if (rot_.data() == nullptr || sponge_sig_.data() == nullptr) return;
  const bool field = sponge_uf_[0].data() != nullptr;
  if (!field && sponge_u_[0] == 0.0 && sponge_u_[1] == 0.0 && sponge_u_[2] == 0.0) return;
  for (auto& v : rot_ut_) v = CView("lattiflow::sponge_u", cfg_.nx, cfg_.ny, cfg_.nz);
  const CView sig = sponge_sig_, u0 = sponge_uf_[0], u1 = sponge_uf_[1], u2 = sponge_uf_[2];
  const CView o0 = rot_ut_[0], o1 = rot_ut_[1], o2 = rot_ut_[2];
  const RotView rot = rot_;
  const double c0 = sponge_u_[0], c1 = sponge_u_[1], c2 = sponge_u_[2];
  Kokkos::parallel_for(
      "lattiflow::rotation_target",
      Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {cfg_.nx, cfg_.ny, cfg_.nz}),
      KOKKOS_LAMBDA(const int x, const int y, const int z) {
        const double s = double(sig(x, y, z));
        if (!(s > 0.0)) return;
        const double t[3] = {field ? double(u0(x, y, z)) : c0, field ? double(u1(x, y, z)) : c1,
                             field ? double(u2(x, y, z)) : c2};
        const double r = double(rot(z, 0));
        const double w[3] = {r * double(rot(z, 1)), r * double(rot(z, 2)), r * double(rot(z, 3))};
        const double wt = w[0] * t[0] + w[1] * t[1] + w[2] * t[2];
        const double inv = 1.0 / (s * s + w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
        o0(x, y, z) = Real(inv * (s * s * t[0] + wt * w[0] - s * (w[1] * t[2] - w[2] * t[1])));
        o1(x, y, z) = Real(inv * (s * s * t[1] + wt * w[1] - s * (w[2] * t[0] - w[0] * t[2])));
        o2(x, y, z) = Real(inv * (s * s * t[2] + wt * w[2] - s * (w[0] * t[1] - w[1] * t[0])));
      });
}

}  // namespace lattiflow::detail
