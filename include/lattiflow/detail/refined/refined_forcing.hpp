// RefinedKokkosSolver: body force, buoyancy, sources, reactions, viscosity per cell, sponge layer.
// The functions are declared, with comments, in refined_impl.hpp.
#pragma once

#include "lattiflow/detail/refined/refined_impl.hpp"

namespace lattiflow::detail {

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_body_force_field(const VectorFn& fn) {
  require_built("set_body_force_field");
  const auto f = vector_cells(fn, "set_body_force_field: the force");
  const bool any = any_nonzero(f);
  force_fn_ = any ? fn : VectorFn();
  for (int L = 0; L < num_levels(); ++L)  // new views: the state keeps the old ones
    for (int a = 0; a < D; ++a)
      (has_force_formula() ? levels_[L].base : given_force(levels_[L])).f[a] =
          any ? to_cells(L, f[L], std::ldexp(1.0, -L), "lattiflow::refined_body_force", a, 3)
              : CView();
  Kokkos::fence();
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_body_force_formula(const std::vector<Formula>& force) {
  require_built("set_body_force_formula");
  no_two_fluids("set_body_force_formula");
  check_force_formula(force, D, int(scalars_.size()));
  change_force([&] { force_formula_ = force; });
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_scalar_source(int s, const RefinedScalarSource& src) {
  info(s, "set_scalar_source");
  require_built("set_scalar_source");
  std::vector<std::vector<double>> q;
  if (src.field) q = eval_cells(src.field);
  const bool any = any_nonzero(q);
  std::vector<SrcT> before;
  for (int L = 0; L < num_levels(); ++L) before.push_back(sources(L));
  scalars_[s].rate = src.rate;
  scalars_[s].field = any ? src.field : ScalarFn();
  scalars_[s].q_formula = Formula();
  for (int a = 0; a < 3; ++a) scalars_[s].g[a] = a < D ? src.velocity[a] : 0.0;
  for (int L = 0; L < num_levels(); ++L)
    levels_[L].sc[s].q =
        any ? to_cells(L, q[L], std::ldexp(1.0, -L), "lattiflow::refined_source") : CView();
  for (int L = 0; L < num_levels(); ++L) shift_source(L, s, before[L], sources(L));
  Kokkos::fence();
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_scalar_source_rate(int s, double rate) {
  info(s, "set_scalar_source_rate");
  require_built("set_scalar_source_rate");
  std::vector<SrcT> before;
  for (int L = 0; L < num_levels(); ++L) before.push_back(sources(L));
  scalars_[s].rate = rate;
  for (int L = 0; L < num_levels(); ++L) shift_source(L, s, before[L], sources(L));
  Kokkos::fence();
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_scalar_source_formula(int s, const Formula& source) {
  if (info(s, "set_scalar_source_formula").fv)
    throw std::logic_error("lattiflow::set_scalar_source_formula: finite-volume scalars "
                           "(ScalarScheme::Weno5, Muscl, ...) do not support a source formula yet");
  require_built("set_scalar_source_formula");
  check_source_formula(source, int(scalars_.size()));
  std::vector<SrcT> before;
  for (int L = 0; L < num_levels(); ++L) {
    before.push_back(sources(L));
    if (!before[L].scalar.on[s]) store_scalar_values(L);
  }
  scalars_[s].q_formula = source;
  scalars_[s].field = ScalarFn();
  for (int L = 0; L < num_levels(); ++L)
    levels_[L].sc[s].q =
        source.op.empty() ? CView() : CView("lattiflow::refined_source", Shape::cells, levels_[L].nblocks);
  for (int L = 0; L < num_levels(); ++L) {
    fill_sources(L, double(time_step_));
    shift_source(L, s, before[L], sources(L));
  }
  Kokkos::fence();
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_reaction(int s, const Formula& reaction) {
  info(s, "set_reaction");
  require_built("set_reaction");
  check_reaction(reaction, scalars_, s);
  if (scalars_[s].fv) {  // fv_react() reads it at the next window
    scalars_[s].reaction = reaction;
    return;
  }
  for (int L = 0; L < num_levels(); ++L) store_scalar_values(L);  // the values that the formula reads
  with_reactions(kNoScalar, [&] { scalars_[s].reaction = reaction; });
  Kokkos::fence();
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_viscosity(const Formula& nu, double lowest,
    double highest) {
  require_built("set_viscosity");
  if (nu.op.empty()) {
    viscosity_formula_ = Formula();
    for (Level& l : levels_) {
      l.rate = l.shear = CView();
      resize_records(l);
    }
    return;
  }
  check_viscosity_formula(nu, lowest, highest, int(scalars_.size()));
  check_viscosity_support("set_viscosity");
  for (int L = 0; L < num_levels(); ++L) store_scalar_values(L);  // the values that the formula reads
  const bool first = !has_viscosity(), shear = formula_has(nu, Formula::ShearRate, Formula::ShearRate);
  viscosity_formula_ = nu;
  nu_lowest_ = lowest;
  nu_highest_ = highest;
  nu_fixed_ = formula_is_fixed(nu);
  if (shear && levels_[0].shear.data() == nullptr) shear_known_ = false;
  for (int L = 0; L < num_levels(); ++L) {
    Level& l = levels_[L];
    if (first) {  // the records are those of a step with one viscosity
      l.rate = CView("lattiflow::viscosity_rate", Shape::cells, l.nblocks);
      Kokkos::deep_copy(l.rate, Real(1.0 / (3.0 * state_viscosity(L) + 0.5)));
      resize_records(l);
      store_viscosity(L, l.mom_new);
      store_viscosity(L, l.mom_old);
    }
    if (!shear)
      l.shear = CView();
    else if (l.shear.data() == nullptr)
      l.shear = CView("lattiflow::shear_rate", Shape::cells, l.nblocks);
    if (nu_fixed_) update_viscosity(L, l.rate);
  }
  Kokkos::fence();
}

template <class S, class Exec, class Real, int B>
long long RefinedKokkosSolver<S, Exec, Real, B>::viscosity_limited() const {
  long long n = 0;
  for (int L = 0; has_viscosity() && L < num_levels(); ++L) {
    long long here = 0;
    know_shear();
    Kokkos::parallel_reduce("lattiflow::viscosity_limited", Policy(0, index_t(Shape::interior) * levels_[L].nblocks),
                            viscosity_fill(L, CView()), here);
    n += here;
  }
  return n;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_buoyancy_field(int s, const VectorFn& b,
    double reference) {
  info(s, "set_buoyancy_field");
  require_built("set_buoyancy_field");
  no_two_fluids("set_buoyancy_field");
  const auto v = vector_cells(b, "set_buoyancy_field: the buoyancy");
  change_force([&] {
    scalars_[s].buoyancy = b;
    scalars_[s].buoyancy_reference = reference;
    for (int L = 0; L < num_levels(); ++L)
      for (int a = 0; a < D; ++a)
        levels_[L].sc[s].b[a] = b ? to_cells(L, v[L], 1.0, "lattiflow::refined_buoyancy", a, 3) : CView();
  });
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_brinkman(const ScalarFn& alpha) {
  require_built("set_brinkman");
  if (!alpha) throw std::invalid_argument("lattiflow::set_brinkman: empty function");
  if (sponge_on() && !brinkman_)
    throw std::logic_error("lattiflow::set_brinkman: a Brinkman field cannot be combined with a "
                           "sponge layer (set_sponge)");
  if (rotation_on())
    throw std::logic_error("lattiflow::set_brinkman: a Brinkman field cannot be combined with a "
                           "rotation that differs from plane to plane (set_rotation_profile)");
  const std::vector<std::vector<double>> a = eval_cells(alpha);
  for (const auto& l : a)
    for (double v : l)
      if (!(v >= 0.0) || !std::isfinite(v))
        throw std::invalid_argument("lattiflow::set_brinkman: alpha must be finite and >= 0");
  brinkman_ = any_nonzero(a);
  sponge_fn_ = {};
  if (brinkman_) sponge_fn_.rate = alpha;
  for (int L = 0; L < num_levels(); ++L) {
    levels_[L].sponge = {};
    if (brinkman_)
      levels_[L].sponge.sig =
          to_cells(L, a[L], std::ldexp(1.0, -L), "lattiflow::refined_brinkman");
  }
  for (double& u : sponge_u_) u = 0.0;
  for (int a = 0; a < 6; ++a) sponge_w_[a] = a < 3 ? 1.0 : 0.0;
  Kokkos::fence();
}

template <class S, class Exec, class Real, int B>
std::vector<double> RefinedKokkosSolver<S, Exec, Real, B>::brinkman(int M) const {
  require_built("brinkman");
  const auto n = grid(M);
  std::vector<double> out(std::size_t(n[0]) * n[1] * n[2], 0.0);
  for (int L = 0; brinkman_ && L < num_levels(); ++L) {
    const auto sig =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), levels_[L].sponge.sig);
    for_each_sample(L, M, [&](int b, int r, std::size_t o, double wgt) {
      int x, y, z;
      Shape::coords(r, x, y, z);
      out[o] += wgt * std::ldexp(double(sig(Shape::index(x, y, z), b)), L);
    });
  }
  return out;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_sponge(const RefinedSponge& sp) {
  require_built("set_sponge");
  if (brinkman_)
    throw std::logic_error("lattiflow::set_sponge: a sponge layer cannot be combined with a "
                           "Brinkman field (set_brinkman)");
  const int ns = int(scalars_.size());
  for (double w : sp.directions)
    if (!(w >= 0.0 && w <= 1.0))
      throw std::invalid_argument("lattiflow::set_sponge: directions are factors of the rate, "
                                  "each from 0 to 1 (got " + std::to_string(w) + ")");
  for (double w : sp.rotation)
    if (!(w >= -1.0 && w <= 1.0))
      throw std::invalid_argument("lattiflow::set_sponge: the rotation is a factor of the rate, "
                                  "each component from -1 to 1 (got " + std::to_string(w) + ")");
  std::vector<std::vector<double>> rate;
  if (sp.rate) rate = eval_cells(sp.rate);
  for (const auto& l : rate)
    for (double r : l)
      if (!(r >= 0.0 && r < 2.0))
        throw std::invalid_argument(
            "lattiflow::set_sponge: the rate must be >= 0 and below 2 per level-0 time step (got " +
            std::to_string(r) + "). A difference to the target shrinks by (1 - rate/2) / (1 + "
            "rate/2) per step: at rate 2 it is gone in one step and the velocity of the cell "
            "can no longer be read from its populations. Use rates well below 1.");
  if (int(sp.scalars.size()) > ns || int(sp.scalar_fields.size()) > ns)
    throw std::invalid_argument("lattiflow::set_sponge: got scalar targets for " +
                                std::to_string(std::max(sp.scalars.size(), sp.scalar_fields.size())) +
                                " scalars, but the solver has " + std::to_string(ns) +
                                " (call add_scalar() first)");
  const bool any = any_nonzero(rate);
  if (any && rotation_on() && !plain_sponge(sp.directions, sp.rotation))
    throw std::logic_error("lattiflow::set_sponge: with a rotation that differs from plane to "
                           "plane (set_rotation_profile) the sponge needs the same rate in "
                           "every direction and no rotation of its own");
  sponge_fn_ = any ? sp : RefinedSponge();
  std::vector<std::vector<double>> ut;  // the target velocity profile: 3 values per cell
  if (any && sp.velocity_field) {
    ut.resize(num_levels());
    for (int L = 0; L < num_levels(); ++L) {
      std::vector<double> x, y, z;
      cell_centres(L, x, y, z);
      ut[L].assign(3 * x.size(), 0.0);
      sp.velocity_field(x.size(), x.data(), y.data(), z.data(), ut[L].data());
    }
  }
  std::vector<std::vector<std::vector<double>>> tf(ns);  // the scalars' target profiles
  for (std::size_t k = 0; any && k < sp.scalar_fields.size(); ++k)
    if (sp.scalar_fields[k]) tf[k] = eval_cells(sp.scalar_fields[k]);
  std::vector<SrcT> before;
  for (int L = 0; L < num_levels(); ++L) before.push_back(sources(L));
  sponge_max_.assign(num_levels(), 0.0);
  for (int L = 0; any && L < num_levels(); ++L)
    for (double r : rate[L]) sponge_max_[L] = std::max(sponge_max_[L], std::ldexp(r, -L));
  for (int L = 0; L < num_levels(); ++L) {
    Level& l = levels_[L];
    l.sponge.sig =
        any ? to_cells(L, rate[L], std::ldexp(1.0, -L), "lattiflow::refined_sponge_rate") : CView();
    for (int a = 0; a < 3; ++a) {
      l.sponge.utf[a] = CView();
      if (ut.empty()) continue;  // the third component of a 2D profile is zero
      l.sponge.utf[a] = a < D ? to_cells(L, ut[L], 1.0, "lattiflow::refined_sponge_u", a, 3)
                              : CView("lattiflow::refined_sponge_u", Shape::cells, l.nblocks);
    }
  }
  for (int a = 0; a < 3; ++a) {
    sponge_u_[a] = a < D ? sp.velocity[a] : 0.0;
    sponge_w_[a] = a < D ? sp.directions[a] : 1.0;
    sponge_w_[3 + a] = D == 3 || a == 2 ? sp.rotation[a] : 0.0;  // 2D: about z
  }
  for (int s = 0; s < ns; ++s) {
    const std::size_t k = std::size_t(s);
    ScalarInfo& sc = scalars_[s];
    sc.relax = false;
    sc.target = 0.0;
    for (Level& l : levels_) l.sc[s].tf = CView();
    if (!any) continue;
    if (!tf[k].empty()) {
      sc.relax = true;
      for (int L = 0; L < num_levels(); ++L)
        levels_[L].sc[s].tf = to_cells(L, tf[k][L], 1.0, "lattiflow::refined_sponge_c");
    } else if (k < sp.scalars.size() && !std::isnan(sp.scalars[k])) {
      sc.relax = true;
      sc.target = sp.scalars[k];
    }
  }
  for (int L = 0; L < num_levels(); ++L) {
    const SrcT after = sources(L);
    for (int s = 0; s < ns; ++s) shift_source(L, s, before[L], after);
  }
  update_rotation_target();
  Kokkos::fence();
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::set_rotation_profile(const VectorFn& f) {
  require_built("set_rotation_profile");
  if (!f) {
    rotation_fn_ = VectorFn();
    for (Level& l : levels_)
      for (auto& v : l.sponge.rot) v = CView();
    update_rotation_target();
    return;
  }
  if (D != 3)
    throw std::invalid_argument("lattiflow::set_rotation_profile: a rotation that differs from "
                                "plane to plane of the z axis needs a 3D solver");
  if (brinkman_)
    throw std::logic_error("lattiflow::set_rotation_profile: cannot be combined with a Brinkman "
                           "field (set_brinkman)");
  if (sponge_on() && !plain_sponge({sponge_w_[0], sponge_w_[1], sponge_w_[2]},
                                   {sponge_w_[3], sponge_w_[4], sponge_w_[5]}))
    throw std::logic_error("lattiflow::set_rotation_profile: cannot be combined with a sponge "
                           "whose rate differs between the directions or that has a rotation "
                           "of its own (a drag, a uniform rotation)");
  // Per padded cell of every level: the rate of its plane, the largest component (as the
  // regular solver), and the direction.
  std::vector<std::vector<double>> q(num_levels());
  for (int L = 0; L < num_levels(); ++L) {
    std::vector<double> x, y, z;
    cell_centres(L, x, y, z);
    std::vector<double> v(3 * x.size(), 0.0);
    f(x.size(), x.data(), y.data(), z.data(), v.data());
    q[L].assign(4 * x.size(), 0.0);
    for (std::size_t i = 0; i < x.size(); ++i) {
      const double* c = v.data() + 3 * i;
      for (int k = 0; k < 3; ++k)
        if (!(c[k] > -2.0 && c[k] < 2.0))
          throw std::invalid_argument(
              "lattiflow::set_rotation_profile: each component of the Coriolis parameter must "
              "be below 2 in size, per level-0 time step (got " + std::to_string(c[k]) + ")");
      rotation_parts(c, q[L].data() + 4 * i);
    }
  }
  rotation_fn_ = f;  // for the blocks that adaptive refinement makes (refined_rebuild.hpp)
  // New views: the state of the outputs keeps the old ones until the next step.
  for (int L = 0; L < num_levels(); ++L)
    for (int k = 0; k < 4; ++k)
      levels_[L].sponge.rot[k] = to_cells(L, q[L], k == 0 ? std::ldexp(1.0, -L) : 1.0,
                                          "lattiflow::refined_rotation", k, 4);
  update_rotation_target();
  Kokkos::fence();
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::rotation_target(Level& l) {
  {
    for (auto& v : l.sponge.rut) v = CView();
    if (l.sponge.rot[0].data() == nullptr || l.sponge.sig.data() == nullptr) return;
    const bool field = l.sponge.utf[0].data() != nullptr;
    if (!field && sponge_u_[0] == 0.0 && sponge_u_[1] == 0.0 && sponge_u_[2] == 0.0) return;
    const int nb = int(l.sponge.sig.extent(1));  // also of a level that is being made (rebuild)
    for (auto& v : l.sponge.rut) v = CView("lattiflow::refined_sponge_u", Shape::cells, nb);
    const CView sig = l.sponge.sig, u0 = l.sponge.utf[0], u1 = l.sponge.utf[1],
                u2 = l.sponge.utf[2];
    const CView o0 = l.sponge.rut[0], o1 = l.sponge.rut[1], o2 = l.sponge.rut[2];
    const CView r0 = l.sponge.rot[0], r1 = l.sponge.rot[1], r2 = l.sponge.rot[2],
                r3 = l.sponge.rot[3];
    const double c0 = sponge_u_[0], c1 = sponge_u_[1], c2 = sponge_u_[2];
    Kokkos::parallel_for(
        "lattiflow::refined_rotation_target", Policy(0, index_t(Shape::cells) * nb),
        KOKKOS_LAMBDA(const index_t idx) {
          const int b = idx / Shape::cells, p = idx - b * Shape::cells;
          const double s = double(sig(p, b));
          if (!(s > 0.0)) return;
          const double t[3] = {field ? double(u0(p, b)) : c0, field ? double(u1(p, b)) : c1,
                               field ? double(u2(p, b)) : c2};
          const double r = double(r0(p, b));
          const double w[3] = {r * double(r1(p, b)), r * double(r2(p, b)), r * double(r3(p, b))};
          const double wt = w[0] * t[0] + w[1] * t[1] + w[2] * t[2];
          const double inv = 1.0 / (s * s + w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
          o0(p, b) = Real(inv * (s * s * t[0] + wt * w[0] - s * (w[1] * t[2] - w[2] * t[1])));
          o1(p, b) = Real(inv * (s * s * t[1] + wt * w[1] - s * (w[2] * t[0] - w[0] * t[2])));
          o2(p, b) = Real(inv * (s * s * t[2] + wt * w[2] - s * (w[0] * t[1] - w[1] * t[0])));
        });
  }
}

template <class S, class Exec, class Real, int B>
bool RefinedKokkosSolver<S, Exec, Real, B>::source_on(int s) const {
  const ScalarInfo& sc = scalars_[s];
  return sc.rate != 0.0 || sc.g[0] != 0.0 || sc.g[1] != 0.0 || sc.g[2] != 0.0 ||
         on_any_level([s](const Level& l) {  // no scalars yet during build()
           return s < int(l.sc.size()) && l.sc[s].q.data() != nullptr;
         }) ||
         (sponge_on() && sc.relax) || sc.buoyancy || (in_reaction(scalars_, s) && !sc.fv) ||
         std::any_of(force_formula_.begin(), force_formula_.end(),
                     [s](const Formula& f) { return formula_names(f, s); });
}

template <class S, class Exec, class Real, int B>
bool RefinedKokkosSolver<S, Exec, Real, B>::sources_on() const {
  if (sponge_on() || force_field_on()) return true;
  for (int s = 0; s < int(scalars_.size()); ++s)
    if (!scalars_[s].fv && source_on(s)) return true;
  return false;
}

template <class S, class Exec, class Real, int B>
bool RefinedKokkosSolver<S, Exec, Real, B>::any_stress() const {
  for (int id = 1; id < next_id_; ++id)
    if (table_host_(id).sx != Real(0) || table_host_(id).sy != Real(0) ||
        table_host_(id).sz != Real(0))
      return true;
  return false;
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::plane_sources(int L, bool output) const -> SrcPlanesT {
  const SrcT s = sources(L, output);
  SrcPlanesT t;
  t.sponge = s.sponge;
  t.scalar = s.scalar;
  for (int k = 0; k < 4; ++k) t.rot[k] = s.rot[k];
  for (int k = 0; k < kMaxScalars; ++k) t.keep[k] = s.keep[k];
  return t;
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::reaction_sources(int L, bool output) const -> SrcReactT {
  const SrcPlanesT s = plane_sources(L, output);
  SrcReactT t;
  t.sponge = s.sponge;
  t.scalar = s.scalar;
  for (int k = 0; k < 4; ++k) t.rot[k] = s.rot[k];
  for (int k = 0; k < kMaxScalars; ++k) t.keep[k] = s.keep[k];
  t.react = {pack_reactions<Real>(scalars_), places(L), levels_[L].rate};
  return t;
}

template <class S, class Exec, class Real, int B>
template <class Fn>
void RefinedKokkosSolver<S, Exec, Real, B>::with_sources(int L, const Fn& fn) const {
  if (all_terms())
    fn(reaction_sources(L));
  else if (planes_on())
    fn(plane_sources(L));
  else if (sources_on())
    fn(sources(L));
  else
    fn(NoBlockSources{});
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::sources(int L, bool output) const -> SrcT {
  SrcT t;
  const Level& l = levels_[L];
  const double scale = std::ldexp(1.0, -L);
  const auto& sp = output ? l.sponge_state : l.sponge;
  t.sponge.sponge = sp.sig.data() != nullptr;
  t.sponge.sig = {sp.sig};
  for (int a = 0; a < 6; ++a)
    t.sponge.w[a] = Real(output ? sponge_w_state_[a] : sponge_w_[a]);
  for (int a = 0; a < 3; ++a) {
    t.sponge.ut[a] = Real(output ? sponge_u_state_[a] : sponge_u_[a]);
    t.sponge.utf[a] = {sp.utf[a]};
    t.sponge.ff[a] = {(output ? l.force_state : l.force).f[a]};
  }
  if (sp.rot[0].data() != nullptr) {
    for (int k = 0; k < 4; ++k) t.rot[k] = sp.rot[k];
    for (int a = 0; a < 3; ++a) {
      t.sponge.ut[a] = Real(0);
      t.sponge.utf[a] = {sp.rut[a]};
    }
  }
  for (int s = 0; s < int(l.sc.size()); ++s) {
    const ScalarInfo& sc = scalars_[s];
    t.scalar.on[s] = kept(s);
    t.scalar.rate[s] = Real(sc.rate * scale);
    for (int a = 0; a < 3; ++a) t.scalar.g[s][a] = Real(sc.g[a] * scale);
    t.scalar.q[s] = {l.sc[s].q};
    t.scalar.relax[s] = sponge_on() && sc.relax;
    t.scalar.target[s] = Real(sc.target);
    t.scalar.tf[s] = {l.sc[s].tf};
  }
  t.scalar.sig = {l.sponge.sig};
  if (force_reads_flow())
    for (int s = 0; s < int(l.sc.size()); ++s) t.keep[s] = l.sc[s].c;
  return t;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::sync_sponge_state() {
  for (Level& l : levels_) {
    l.sponge_state = l.sponge;
    l.force_state = l.force;
    l.given_state = l.force_given;
  }
  fv_state_b_ = fv_force_b_;
  force_fn_state_ = force_fn_;
  formula_state_ = has_force_formula();
  for (int a = 0; a < 3; ++a) sponge_u_state_[a] = sponge_u_[a];
  for (int a = 0; a < 6; ++a) sponge_w_state_[a] = sponge_w_[a];
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::cell_centres(int L, std::vector<double>& x,
    std::vector<double>& y,
    std::vector<double>& z) const {
  const Level& l = levels_[L];
  const auto n = grid(L);
  const double h = std::ldexp(1.0, -L);
  const std::size_t total = std::size_t(Shape::cells) * l.nblocks;
  x.assign(total, 0.0);
  y.assign(total, 0.0);
  z.assign(total, 0.0);
  for (int b = 0; b < l.nblocks; ++b)
    for (int p = 0; p < Shape::cells; ++p) {
      int c[3];
      Shape::place(p, c[0], c[1], c[2]);
      double* out[3] = {&x[std::size_t(b) * Shape::cells + p], &y[std::size_t(b) * Shape::cells + p],
                        &z[std::size_t(b) * Shape::cells + p]};
      for (int d = 0; d < D; ++d)
        *out[d] = ((l.coords[b][d] * kB + c[d] + n[d]) % n[d] + 0.5) * h;
    }
}

template <class S, class Exec, class Real, int B>
std::vector<std::vector<double>> RefinedKokkosSolver<S, Exec, Real,
    B>::eval_cells(const ScalarFn& fn) const {
  std::vector<std::vector<double>> v(num_levels());
  for (int L = 0; L < num_levels(); ++L) {
    std::vector<double> x, y, z;
    cell_centres(L, x, y, z);
    v[L].resize(x.size());
    fn(x.size(), x.data(), y.data(), z.data(), v[L].data());
  }
  return v;
}

template <class S, class Exec, class Real, int B>
std::vector<std::vector<double>> RefinedKokkosSolver<S, Exec, Real,
    B>::vector_cells(const VectorFn& fn, const char* what) const {
  std::vector<std::vector<double>> f(fn ? num_levels() : 0);
  for (int L = 0; L < int(f.size()); ++L) {
    std::vector<double> x, y, z;
    cell_centres(L, x, y, z);
    f[L].assign(3 * x.size(), 0.0);
    fn(x.size(), x.data(), y.data(), z.data(), f[L].data());
    for (double v : f[L])
      if (!std::isfinite(v))
        throw std::invalid_argument(std::string("lattiflow::") + what + " must be finite");
  }
  return f;
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::to_cells(int L, const std::vector<double>& v,
    double scale, const char* label,
    int first, int stride) const -> CView {
  const Level& l = levels_[L];
  CView dv(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), Shape::cells,
           l.nblocks);
  auto mirror = Kokkos::create_mirror_view(dv);
  for (int b = 0; b < l.nblocks; ++b)
    for (int p = 0; p < Shape::cells; ++p)
      mirror(p, b) = Real(v[(std::size_t(b) * Shape::cells + p) * stride + first] * scale);
  Kokkos::deep_copy(dv, mirror);
  return dv;
}

template <class S, class Exec, class Real, int B>
bool RefinedKokkosSolver<S, Exec, Real, B>::any_nonzero(const std::vector<std::vector<double>>& v) {
  for (const auto& l : v)
    for (double a : l)
      if (a != 0.0) return true;
  return false;
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::info(int s, const char* what) const -> const ScalarInfo& {
  if (scalars_.empty())
    throw std::logic_error(std::string("lattiflow::") + what + ": call add_scalar(diffusivity) first");
  if (s < 0 || s >= int(scalars_.size()))
    throw std::out_of_range(std::string("lattiflow::") + what + ": scalar index " +
                            std::to_string(s) + " out of range (have " +
                            std::to_string(scalars_.size()) + ")");
  return scalars_[s];
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::places(const Level& l, int L) const -> Places {
  if (l.where.extent(0) != l.coords.size()) {
    l.where = WhereView("lattiflow::block_places", l.nblocks);
    Kokkos::deep_copy(l.where, Kokkos::View<const int* [3], Kokkos::LayoutRight, Kokkos::HostSpace,
                                            Kokkos::MemoryTraits<Kokkos::Unmanaged>>(l.coords[0].data(),
                                                                                     l.nblocks));
  }
  Places p{l.where, {}, std::ldexp(1.0, -L)};
  const auto n = grid(L);
  for (int a = 0; a < 3; ++a) p.n[a] = n[a];
  return p;
}

template <class S, class Exec, class Real, int B>
template <class Kernel>
void RefinedKokkosSolver<S, Exec, Real, B>::visit_cells(const char* name, const Level& l,
    bool every, const Kernel& k) const {
  const BlockVisit<D, B, Real, HaloView, Kernel> v{k, l.halo};
  using I = Kokkos::IndexType<index_t>;
  if (every) {
    Kokkos::parallel_for(name, Kokkos::RangePolicy<Exec, EveryCell, I>(0, index_t(Shape::cells) * l.nblocks), v);
    return;
  }
  Kokkos::parallel_for(name, Kokkos::RangePolicy<Exec, InteriorCells, I>(0, index_t(Shape::interior) * l.nblocks), v);
  if (l.halo.extent(0) > 0)
    Kokkos::parallel_for(name, Kokkos::RangePolicy<Exec, LevelHalos, I>(0, l.halo.extent(0)), v);
}

template <class S, class Exec, class Real, int B>
template <class Set>
void RefinedKokkosSolver<S, Exec, Real, B>::change_force(const Set& set) {
  const bool before = has_force_formula();
  for (int L = 0; L < num_levels(); ++L) store_scalar_values(L);  // the values that the force reads
  set();
  const bool now = has_force_formula(), flow = force_reads_flow();
  for (Level& l : levels_) {
    auto& f = given_force(l);
    if (!before) l.base = f;
    for (int a = 0; a < D; ++a) {
      f.f[a] = now ? CView("lattiflow::refined_force_formula", Shape::cells, l.nblocks) : l.base.f[a];
      for (auto* v : {&l.prev, &l.prev2})
        v->f[a] = flow ? CView("lattiflow::refined_force_prev", Shape::cells, l.nblocks) : CView();
    }
    if (!now) l.base = {};
  }
  force_known_ = false;
  Kokkos::fence();
  start_again();
}

template <class S, class Exec, class Real, int B>
template <class T>
auto RefinedKokkosSolver<S, Exec, Real, B>::force_value(double time, int n) const -> ForceValue<T> {
  ForceValue<T> v;
  for (int a = 0; a < int(force_formula_.size()); ++a) v.formula[a] = Program<T>(force_formula_[a]);
  v.time = time;
  v.n = n;
  for (int s = 0; s < n; ++s) {
    v.buoyant[s] = bool(scalars_[s].buoyancy);
    v.reference[s] = scalars_[s].buoyancy_reference;
  }
  return v;
}

template <class S, class Exec, class Real, int B>
template <class T>
void RefinedKokkosSolver<S, Exec, Real, B>::fill_force(int L, double time, bool every) {
  Level& l = levels_[L];
  const auto ib = ibm_.field(L);
  BlockForceFill<S, T, FView, CView, FlagView, TableView, Places, ScalarsT, SrcT, std::decay_t<decltype(ib)>> k;
  k.value = force_value<T>(time, int(l.sc.size()));
  k.flow = force_reads_flow();
  k.velocity = formula_has(force_formula_, Formula::VelocityX, Formula::VelocityZ);
  k.extrapolate = k.flow && force_known_;
  for (int s = 0; s < k.value.n; ++s) {
    k.a.c[s] = l.sc[s].c;
    for (int a = 0; a < D; ++a) k.a.b[s][a] = l.sc[s].b[a];
  }
  k.places = places(L);
  k.g = l.cur;
  k.flags = l.flags;
  k.table = table_;
  k.sc = scalars_for(L, true, true);
  k.src = sources(L, true);
  k.ib = ib;
  k.nu = state_viscosity(L);
  const auto& out = given_force(l);
  for (int a = 0; a < D; ++a) {
    k.a.base[a] = l.base.f[a], k.a.force[a] = out.f[a];
    k.a.prev[a] = l.prev.f[a], k.a.prev2[a] = l.prev2.f[a];
  }
  visit_cells("lattiflow::refined_force_formula", l, every, k);
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::check_viscosity_support(const char* what) const {
  const char* no = nullptr;
  if (cfg_.smagorinsky != 0.0) no = "the Smagorinsky model (LES)";
  else if (cfg_.collision == Collision::HRR) no = "the HRR collision";
  else if (two_.on) no = "two fluids (a phase field)";
  else if (any_fv()) no = "finite-volume scalars (ScalarScheme::Weno5, Muscl, ...)";
  else if (next_porous_ > kFirstPorousId) no = "porous zones and porous shapes";
  if (no)
    throw std::logic_error(std::string("lattiflow::") + what + ": a viscosity per cell "
                           "(set_viscosity) cannot be combined with " + no + " yet");
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::store_viscosity(int L, const MView& out) const {
  const Level& l = levels_[L];
  if (l.mom_cells.extent(0) > 0)
    Kokkos::parallel_for("lattiflow::store_viscosity", Policy(0, l.mom_cells.extent(0)),
                         ViscosityColumns<Real, CView, CellList, MView>{l.mom_cells, l.rate, CView(), out, kRecord<D>,
                                                                        Real(std::ldexp(1.0, L))});
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::resize_records(Level& l) const {
  for (MView* m : {&l.mom_old, &l.mom_new}) {
    const MView now("lattiflow::moments", m->extent(0), record_width());
    const auto same = std::make_pair(0, kRecord<D>);
    Kokkos::deep_copy(Kokkos::subview(now, Kokkos::ALL, same), Kokkos::subview(*m, Kokkos::ALL, same));
    *m = now;
  }
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::start_shear() {
  const ViscosityT model = viscosity_model();
  for (const Level& l : levels_) Kokkos::deep_copy(l.mom_old, l.mom_new);
  for (int L = 0; L < num_levels(); ++L) fill_halos(L, Real(1), level_model(L, model));
  for (int L = 0; L < num_levels(); ++L) start_shear(L, level_model(L, model), reaction_sources(L));
  if (nu_fixed_) return;
  for (int L = 0; L < num_levels(); ++L) {  // the records of the first step: with the viscosity of this state
    update_viscosity(L, levels_[L].rate);
    store_viscosity(L, levels_[L].mom_new);
    store_viscosity(L, levels_[L].mom_old);
  }
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::viscosity_values(int L, const ValuesView& d) const {
  Kokkos::deep_copy(d, (cfg_.tau - 0.5) / 3.0);
  if (!has_viscosity()) return;
  know_shear();
  CView rate = levels_[L].rate;
  if (!nu_fixed_) {
    rate = CView("lattiflow::viscosity_now", Shape::cells, levels_[L].nblocks);
    update_viscosity(L, rate);
  }
  const double third = std::ldexp(1.0 / 3.0, -L);
  Kokkos::parallel_for(
      "lattiflow::viscosity_values", Policy(0, index_t(Shape::interior) * levels_[L].nblocks),
      KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / Shape::interior, r = idx - index_t(b) * Shape::interior;
        int x, y, z;
        Shape::coords(r, x, y, z);
        d(b, r, 0) = (1.0 / double(rate(Shape::index(x, y, z), b)) - 0.5) * third;
      });
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::fill_sources(const Level& l, int L, double time,
    bool every) {
  for (int s = 0; s < int(l.sc.size()); ++s)
    if (!scalars_[s].q_formula.op.empty())
      visit_cells("lattiflow::refined_source_formula", l, every,
                  BlockSourceFill<double, CView, FlagView, Places>{Program<double>(scalars_[s].q_formula), time,
                                                                   places(l, L), l.flags, l.sc[s].q});
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::buoyancy() const -> Buoyancy<Real> {
  Buoyancy<Real> m;
  double f0[3] = {force_[0], force_[1], force_[2]};
  const bool g = gravity_[0] != 0.0 || gravity_[1] != 0.0 || gravity_[2] != 0.0;
  for (int s = 0; s < int(scalars_.size()); ++s) {
    if (!g || scalars_[s].expansion == 0.0 || scalars_[s].fv) continue;
    m.n = s + 1;
    for (int a = 0; a < 3; ++a) {
      const double b = -gravity_[a] * scalars_[s].expansion;  // F += b (C - C0)
      m.b[s][a] = Real(b);
      f0[a] -= b * scalars_[s].reference;
    }
  }
  for (int a = 0; a < 3; ++a) m.f0[a] = Real(f0[a]);
  return m;
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::start_changed_force() {
  const Buoyancy<Real> now = buoyancy();
  bool changed = now.n != state_force_.n;
  for (int a = 0; a < 3; ++a) {
    changed = changed || now.f0[a] != state_force_.f0[a] || on_any_level([a](const Level& l) {
                return l.force.f[a].data() != l.force_state.f[a].data();
              });
    for (int s = 0; s < now.n; ++s) changed = changed || now.b[s][a] != state_force_.b[s][a];
  }
  if (!changed || num_levels() == 1) return;
  for (int L = 0; L < num_levels(); ++L) {
    const Level& l = levels_[L];
    const FView g = l.cur;
    const FlagView f = l.flags;
    const TableView t = table_;
    const ScalarsT old = scalars_for(L, true, true), sc = scalars_for(L, true);
    const SrcT src_old = sources(L, true), src = sources(L);
    const double m = std::ldexp(1.0, L);
    if (L > 0)
      Kokkos::parallel_for(
          "lattiflow::refined_changed_force", Policy(0, Shape::cells * l.nblocks),
          KOKKOS_LAMBDA(const index_t idx) {
            const int b = idx / Shape::cells, p = idx - b * Shape::cells;
            const CellId id = f(p, b);
            if (is_boundary(id)) return;
            double d[3], j[3] = {0, 0, 0}, rho = 0;  // d: D 2^-L, this level's units
            force_change(old, sc, src_old, src, p, b, d);
            for (int i = 0; i < S::Q; ++i) {
              const double gi = g(p, i, b);
              rho += gi;
              j[0] += gi * S::cx(i);
              j[1] += gi * S::cy(i);
              j[2] += gi * S::cz(i);
            }
            const double h = -0.5 * (m - 1.0) * (id >= kFirstPorousId ? double(t(id).porosity) : 1.0);
            for (int i = 0; i < S::Q; ++i)
              g(p, i, b) += Real(feq<S, double>(i, rho, (j[0] + h * d[0]) / rho,
                                                (j[1] + h * d[1]) / rho, (j[2] + h * d[2]) / rho) -
                                 feq<S, double>(i, rho, j[0] / rho, j[1] / rho, j[2] / rho));
          });
    if (l.mom_cells.extent(0) == 0) continue;
    const MView rec = l.mom_new;
    const CellList cells = l.mom_cells;
    const int ns = int(l.sc.size());
    Kokkos::parallel_for(
        "lattiflow::refined_changed_force_records", Kokkos::RangePolicy<Exec>(0, cells.extent(0)),
        KOKKOS_LAMBDA(const int k) {
          constexpr int K = kMoments<D>, KS = kScalarMoments<D>;
          const int p = cells(k, 0), b = cells(k, 1);
          if (is_boundary(f(p, b))) return;
          double d[3];
          force_change(old, sc, src_old, src, p, b, d);
          const double rho = rec(k, 0), h = -0.5 * (m + 1.0);
          double j[3] = {0, 0, 0}, jn[3] = {0, 0, 0};
          for (int a = 0; a < D; ++a) {
            j[a] = rec(k, 1 + a);
            jn[a] = j[a] + h * d[a];
            rec(k, 1 + a) = Real(jn[a]);
            const int third = D == 2 ? 6 + a : 10 + 2 * a;  // S_abb follow c_s^2 j_a
            rec(k, third) += Real(h * d[a] / 3.0);
            if (D == 3) rec(k, third + 1) += Real(h * d[a] / 3.0);
            for (int s = 0; s < ns; ++s)
              rec(k, K + s * KS + 1 + a) -= Real((double(rec(k, K + s * KS)) - sc.ref[s]) * 0.5 * m * d[a] / rho);
          }
          for (int a = 0; a < D; ++a) {
            rec(k, 1 + D + a) += Real((jn[a] * jn[a] - j[a] * j[a]) / rho);  // S_aa
            for (int c = a + 1; c < D; ++c)                                  // S_xy, S_xz, S_yz
              rec(k, D + D + a + c) += Real((jn[a] * jn[c] - j[a] * j[c]) / rho);
          }
        });
  }
  Kokkos::fence();
}

template <class S, class Exec, class Real, int B>
auto RefinedKokkosSolver<S, Exec, Real, B>::reaction_rate(int L, int s) const -> CView {
  const Level& l = levels_[L];
  const ReactionsT react{pack_reactions<Real>(scalars_), places(L)};
  const CView out("lattiflow::refined_reaction", Shape::cells, l.nblocks);
  const FlagView f = l.flags;
  Kokkos::Array<CView, kMaxScalars> c;
  for (int k = 0; k < int(l.sc.size()); ++k) c[k] = l.sc[k].c;
  Kokkos::parallel_for(
      "lattiflow::refined_reaction_rate", Policy(0, Shape::cells * l.nblocks), KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / Shape::cells, p = idx - b * Shape::cells;
        if (!is_boundary(f(p, b))) out(p, b) = react.rate(s, p, b, [&](int k) { return c[k](p, b); });
      });
  return out;
}

template <class S, class Exec, class Real, int B>
template <class Change>
void RefinedKokkosSolver<S, Exec, Real, B>::with_reactions(int fresh, const Change& change) {
  const int n = int(levels_[0].sc.size());
  std::vector<std::array<CView, kMaxScalars>> before(num_levels());
  for (int L = 0; L < num_levels(); ++L)
    for (int s = 0; s < n; ++s)
      if (reacts(s) && s != fresh && fresh != kAllScalars) before[L][s] = reaction_rate(L, s);
  change();
  bool start[kMaxScalars] = {};  // h_old has changed too: new interface records
  for (int L = 0; L < num_levels(); ++L)
    for (int s = 0; s < n; ++s) {
      const CView after = reacts(s) ? reaction_rate(L, s) : CView();
      if (before[L][s].data() == nullptr && after.data() == nullptr) continue;
      const bool both = s == fresh || fresh == kAllScalars || time_step_ == 0;
      shift_reaction(L, s, before[L][s], after, both);
      start[s] = start[s] || both;
    }
  for (int s = 0; s < n; ++s)
    if (start[s]) init_scalar_moments(s);
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::shift_reaction(int L, int s, const CView& before,
    const CView& after, bool both) {
  const Level& l = levels_[L];
  const FView g = l.cur, h = l.sc[s].h, h2 = l.sc[s].h_old, none;
  const FlagView f = l.flags;
  const TableView t = table_;
  const ScalarsT sc = scalars_for(L, true, true);  // the force of the stored populations
  const SrcT out = sources(L, true);
  const Real fx = sc.buoy.f0[0], fy = sc.buoy.f0[1], fz = sc.buoy.f0[2];
  const double nu = state_viscosity(L), lv = std::ldexp(1.0, -L);
  const auto ib = ibm_.field(L);
  Kokkos::parallel_for(
      "lattiflow::refined_shift_reaction", Policy(0, Shape::cells * l.nblocks), KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / Shape::cells, p = idx - b * Shape::cells;
        if (is_boundary(f(p, b))) return;
        double r[3], v[3];
        block_cell_values<S, SS>(g, none, f, t, sc, fx, fy, fz, nu, lv, 0, p, b, r);
        block_cell_values<S, SS>(g, none, f, t, sc, fx, fy, fz, nu, lv, 1, p, b, v, ib, out);
        const Real jx = Real(r[0] * v[0]), jy = Real(r[0] * v[1]), jz = Real(r[0] * v[2]);
        Real d = 0;
        if (after.data() != nullptr) d += after(p, b);
        if (before.data() != nullptr) d -= before(p, b);
        d *= Real(0.5);
        LATTIFLOW_UNROLL
        for (int i = 0; i < SS::Q; ++i) {
          const Real e = scalar_feq<SS>(i, d, jx, jy, jz);
          h(p, i, b) += e;
          if (both) h2(p, i, b) -= e;
        }
      });
  Kokkos::fence();
}

template <class S, class Exec, class Real, int B>
void RefinedKokkosSolver<S, Exec, Real, B>::shift_source(int L, int s, const SrcT& before,
    const SrcT& after) {
  if (scalars_[s].fv || (!before.scalar.on[s] && !after.scalar.on[s])) return;
  const Level& l = levels_[L];
  const FView g = l.cur, h = l.sc[s].h, none;
  const CView c = l.sc[s].c;
  const FlagView f = l.flags;
  const TableView t = table_;
  const ScalarsT sc = scalars_for(L, true, true);  // the force of the stored populations
  const SrcT out = sources(L, true);
  const Real fx = sc.buoy.f0[0], fy = sc.buoy.f0[1], fz = sc.buoy.f0[2];
  const double nu = state_viscosity(L), lv = std::ldexp(1.0, -L);
  const auto ib = ibm_.field(L);
  Kokkos::parallel_for(
      "lattiflow::refined_shift_source", Policy(0, Shape::cells * l.nblocks),
      KOKKOS_LAMBDA(const index_t idx) {
        const int b = idx / Shape::cells, p = idx - b * Shape::cells;
        if (is_boundary(f(p, b))) return;
        double r[3], v[3];
        block_cell_values<S, SS>(g, none, f, t, sc, fx, fy, fz, nu, lv, 0, p, b, r);
        block_cell_values<S, SS>(g, none, f, t, sc, fx, fy, fz, nu, lv, 1, p, b, v, ib, out);
        const Real jx = Real(r[0] * v[0]), jy = Real(r[0] * v[1]), jz = Real(r[0] * v[2]);
        const Real cv = c(p, b);
        Real d = 0;
        if (after.scalar.on[s]) d += after.scalar.source(s, p, b, 0, jx, jy, jz, cv);
        if (before.scalar.on[s]) d -= before.scalar.source(s, p, b, 0, jx, jy, jz, cv);
        d *= Real(0.5);
        LATTIFLOW_UNROLL
        for (int i = 0; i < SS::Q; ++i) h(p, i, b) += scalar_feq<SS>(i, d, jx, jy, jz);
      });
}

}  // namespace lattiflow::detail
